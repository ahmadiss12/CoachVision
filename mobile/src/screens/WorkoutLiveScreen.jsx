import { useIsFocused, useNavigation } from '@react-navigation/native';
import { withdrawLiveAnalysis } from '../services/live-permission';
import { hasLiveConsent, revokeLiveConsent } from '../services/workout-privacy';
import { useRouter } from 'expo-router';
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
    BackHandler,
    Modal,
    Platform,
    Pressable,
    StyleSheet,
    Text,
    View,
} from 'react-native';
import { WebView } from 'react-native-webview';
import { activateKeepAwakeAsync, deactivateKeepAwake } from 'expo-keep-awake';
import * as Speech from 'expo-speech';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Ionicons } from '@expo/vector-icons';
import { createMockWorkoutStream } from '../services/mock-workout-stream';
import { createLiveSessionSocket, LIVE_TIMEOUT_MESSAGE } from '../services/ws/live-session';
import { POSE_AI_BASE_URL, POSE_AI_LOADER_JS } from '../services/pose-ai-loader';
import { getExerciseMetadata } from '../constants/exercise-metadata';
import { useAppState, useLiveMetrics } from '../state/app-state';
import { colors, getThemeColors } from '../theme/colors';
import { PrimaryButton } from '../components/PrimaryButton';
import { confirmAction } from '../services/dialogs';

// Pace iOS once in the camera loop. A second 60 ms gate on the JS thread
// drops valid updates when the WebView delivers them a few ms apart.
const IOS_SCORING_FPS = 15;
const LANDMARK_SEND_INTERVAL_MS = Platform.OS === 'ios' ? 0 : 60;
const UI_UPDATE_INTERVAL_MS = Platform.OS === 'ios' ? 1000 / 30 : 80;
const POSE_IN_FLIGHT_TIMEOUT_MS = 500;
// Limit queued work without requiring a round trip between consecutive poses.
const MAX_POSE_IN_FLIGHT = 2;
const VOICE_CUE_COOLDOWN_MS = 1200;
const SAME_VOICE_CUE_COOLDOWN_MS = 3500;
const FORM_TONE_META = {
    idle: {
        label: 'Ready',
        icon: 'scan-outline',
        color: '#38bdf8',
        soft: 'rgba(56, 189, 248, 0.16)',
        border: 'rgba(56, 189, 248, 0.36)',
    },
    good: {
        label: 'Good form',
        icon: 'checkmark-circle-outline',
        color: '#22c55e',
        soft: 'rgba(34, 197, 94, 0.18)',
        border: 'rgba(34, 197, 94, 0.42)',
    },
    warning: {
        label: 'Needs control',
        icon: 'alert-circle-outline',
        color: '#fbbf24',
        soft: 'rgba(251, 191, 36, 0.18)',
        border: 'rgba(251, 191, 36, 0.42)',
    },
    danger: {
        label: 'Fix form',
        icon: 'warning-outline',
        color: '#ef4444',
        soft: 'rgba(239, 68, 68, 0.18)',
        border: 'rgba(239, 68, 68, 0.48)',
    },
};

function clampPercent(value) {
    if (!Number.isFinite(value)) {
        return 0;
    }
    return Math.max(0, Math.min(100, Math.round(value)));
}

function getFormTone(metrics, liveStatus, webStatus) {
    if (webStatus === 'error' || liveStatus === 'error') {
        return 'danger';
    }
    if (!metrics || liveStatus === 'idle' || liveStatus === 'connecting') {
        return 'idle';
    }
    const feedback = String(metrics.feedback || '').toLowerCase();
    const formName = String(metrics.formName || '').toLowerCase();
    const confidence = Number(metrics.confidence);
    // The server names the form. Most feedback is guidance ("Lower with control"),
    // so its words alone must not make good form look wrong.
    const isWrong = Boolean(formName) && formName !== 'correct';

    if (feedback.includes('no person') || (isWrong && feedback.includes("don't"))) {
        return 'danger';
    }
    if (Number.isFinite(confidence) && confidence > 0 && confidence < 0.35) {
        return 'danger';
    }
    if (isWrong || (Number.isFinite(confidence) && confidence > 0 && confidence < 0.6)) {
        return 'warning';
    }
    // Not in the starting position yet: there is no form to praise.
    return String(metrics.state || '').toUpperCase() === 'IDLE' ? 'idle' : 'good';
}

const POSE_WEBVIEW_HTML = String.raw`<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta
    name="viewport"
    content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no,viewport-fit=cover"
  />
  <link rel="preconnect" href="https://cdn.jsdelivr.net" crossorigin />
  <link rel="preconnect" href="https://storage.googleapis.com" crossorigin />
  <link rel="dns-prefetch" href="https://cdn.jsdelivr.net" />
  <link rel="dns-prefetch" href="https://storage.googleapis.com" />
  <style>
    html {
      height: 100%;
      min-height: -webkit-fill-available;
    }
    html, body {
      margin: 0;
      position: fixed;
      inset: 0;
      width: 100%;
      height: 100%;
      min-height: 100vh;
      min-height: -webkit-fill-available;
      overflow: hidden;
      background: #000;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    #stage {
      position: fixed;
      inset: 0;
      width: 100%;
      height: 100%;
      min-height: 100vh;
      min-height: -webkit-fill-available;
      overflow: hidden;
      background: #000;
    }
    #video, #overlay {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      min-width: 100%;
      min-height: 100%;
      object-fit: cover;
    }
    #video {
      transform: scaleX(-1);
    }
    #overlay {
      pointer-events: none;
    }
  </style>
</head>
<body>
  <div id="stage">
    <video id="video" autoplay playsinline muted></video>
    <canvas id="overlay"></canvas>
  </div>

  <script>${POSE_AI_LOADER_JS}</script>
  <script type="module">
    // Replaced before the page loads: CPU on Android, where it is faster on
    // mid-range phones and leaves the graphics chip free to draw the screen.
    const PREFERRED_DELEGATE = "__AI_DELEGATE__";
    const SCORING_FPS = ${Platform.OS === 'ios' ? IOS_SCORING_FPS : 0};
    const DETECT_INTERVAL_MS = SCORING_FPS ? 1000 / 30 : 50;
    const POST_INTERVAL_MS = SCORING_FPS ? 1000 / SCORING_FPS : 60;
    const MIN_VISIBILITY = 0.35;
    const CONNECTIONS = [
      [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
      [11, 23], [12, 24], [23, 24], [23, 25], [25, 27],
      [24, 26], [26, 28], [27, 31], [28, 32]
    ];
    const OVERLAY_PALETTES = {
      idle: {
        stroke: "rgba(56, 189, 248, 0.94)",
        joint: "rgba(186, 230, 253, 0.96)",
        glow: "rgba(56, 189, 248, 0.26)"
      },
      good: {
        stroke: "rgba(34, 197, 94, 0.96)",
        joint: "rgba(187, 247, 208, 0.96)",
        glow: "rgba(34, 197, 94, 0.26)"
      },
      warning: {
        stroke: "rgba(251, 191, 36, 0.98)",
        joint: "rgba(254, 240, 138, 0.98)",
        glow: "rgba(251, 191, 36, 0.3)"
      },
      danger: {
        stroke: "rgba(239, 68, 68, 0.98)",
        joint: "rgba(254, 202, 202, 0.98)",
        glow: "rgba(239, 68, 68, 0.34)"
      }
    };

    const video = document.getElementById("video");
    const canvas = document.getElementById("overlay");
    const stage = document.getElementById("stage");
    const ctx = canvas.getContext("2d");
    let canvasCssWidth = 1;
    let canvasCssHeight = 1;
    let landmarker = null;
    let nextDetectAt = 0;
    let nextPostAt = 0;
    let lastVideoTime = -1;
    let overlayTone = "idle";
    const detectTimes = [];

    function post(payload) {
      if (window.ReactNativeWebView) {
        window.ReactNativeWebView.postMessage(JSON.stringify(payload));
      }
    }

    function recentFps(times, now, windowMs) {
      while (times.length && now - times[0] > windowMs) {
        times.shift();
      }
      return Math.round((times.length * 1000) / windowMs);
    }

    function fitCanvas() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const viewport = window.visualViewport || null;
      canvasCssWidth = Math.max(1, Math.round(viewport ? viewport.width : window.innerWidth));
      canvasCssHeight = Math.max(1, Math.round(viewport ? viewport.height : window.innerHeight));
      stage.style.width = canvasCssWidth + "px";
      stage.style.height = canvasCssHeight + "px";
      video.style.width = canvasCssWidth + "px";
      video.style.height = canvasCssHeight + "px";
      canvas.width = Math.round(canvasCssWidth * dpr);
      canvas.height = Math.round(canvasCssHeight * dpr);
      canvas.style.width = canvasCssWidth + "px";
      canvas.style.height = canvasCssHeight + "px";
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    function visibilityOf(point) {
      return point && Number.isFinite(point.visibility) ? point.visibility : 1;
    }

    function screenPoint(point) {
      return {
        x: (1 - point.x) * canvasCssWidth,
        y: point.y * canvasCssHeight
      };
    }

    function overlayStyle() {
      return OVERLAY_PALETTES[overlayTone] || OVERLAY_PALETTES.good;
    }

    function setOverlayTone(tone) {
      if (OVERLAY_PALETTES[tone]) {
        overlayTone = tone;
      }
    }

    function handleNativeMessage(event) {
      try {
        const payload = JSON.parse(event.data);
        if (payload && payload.type === "overlayTone") {
          setOverlayTone(payload.tone);
        }
      } catch {
        // Ignore non-JSON messages from the native wrapper.
      }
    }

    window.addEventListener("message", handleNativeMessage);
    document.addEventListener("message", handleNativeMessage);

    function expandedPoints(landmarks) {
      const points = landmarks.map(screenPoint);
      const visible = points.filter((point, index) => visibilityOf(landmarks[index]) >= MIN_VISIBILITY);
      if (visible.length < 2) {
        return points;
      }

      const minX = Math.min(...visible.map((point) => point.x));
      const maxX = Math.max(...visible.map((point) => point.x));
      const minY = Math.min(...visible.map((point) => point.y));
      const maxY = Math.max(...visible.map((point) => point.y));
      const centerX = (minX + maxX) / 2;
      const centerY = (minY + maxY) / 2;
      const scale = 1.045;
      return points.map((point) => ({
        x: centerX + (point.x - centerX) * scale,
        y: centerY + (point.y - centerY) * scale
      }));
    }

    function drawPose(landmarks) {
      ctx.clearRect(0, 0, canvasCssWidth, canvasCssHeight);
      if (!landmarks) {
        return;
      }

      const style = overlayStyle();
      const points = expandedPoints(landmarks);
      ctx.lineCap = "round";
      ctx.lineJoin = "round";

      const visiblePairs = [];
      for (const pair of CONNECTIONS) {
        const a = landmarks[pair[0]];
        const b = landmarks[pair[1]];
        if (!a || !b || visibilityOf(a) < MIN_VISIBILITY || visibilityOf(b) < MIN_VISIBILITY) {
          continue;
        }
        visiblePairs.push(pair);
      }

      ctx.shadowBlur = 0;
      ctx.lineWidth = 10;
      ctx.strokeStyle = "rgba(0, 0, 0, 0.34)";
      ctx.beginPath();
      for (const pair of visiblePairs) {
        const pa = points[pair[0]];
        const pb = points[pair[1]];
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
      }
      ctx.stroke();

      ctx.shadowBlur = 6;
      ctx.shadowColor = style.glow;
      ctx.lineWidth = 6;
      ctx.strokeStyle = style.stroke;
      ctx.beginPath();
      for (const pair of visiblePairs) {
        const pa = points[pair[0]];
        const pb = points[pair[1]];
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
      }
      ctx.stroke();

      ctx.shadowBlur = 4;
      ctx.shadowColor = style.glow;
      ctx.fillStyle = style.joint;
      for (let index = 0; index < landmarks.length; index += 1) {
        const landmark = landmarks[index];
        if (visibilityOf(landmark) < MIN_VISIBILITY) {
          continue;
        }
        const p = points[index];
        ctx.beginPath();
        ctx.arc(p.x, p.y, 6.25, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.shadowBlur = 0;
    }

    async function startCamera() {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error("Camera API is not available in this WebView.");
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: "user",
          width: { ideal: 640 },
          height: { ideal: 480 },
          frameRate: { ideal: 30, max: 30 }
        }
      });
      if (cameraStopped) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      video.srcObject = stream;
      await video.play();
      post({
        type: "cameraReady",
        videoWidth: video.videoWidth || 0,
        videoHeight: video.videoHeight || 0
      });
    }

    async function startModel() {
      post({ type: "aiStatus", phase: "loading" });
      let lastProgressAt = 0;
      const files = await window.CoachVisionAi.getFiles((done, total, fromNetwork) => {
        const now = Date.now();
        if (!fromNetwork || (now - lastProgressAt < 400 && done < total)) {
          return;
        }
        lastProgressAt = now;
        post({ type: "aiStatus", phase: "downloading", done, total });
      });
      post({ type: "aiStatus", phase: "starting" });
      let created = null;
      try {
        created = await window.CoachVisionAi.createLandmarker(files, PREFERRED_DELEGATE);
      } catch (error) {
        // The saved files may be damaged: drop them so a retry downloads fresh copies.
        await window.CoachVisionAi.clearFiles();
        error.code = "failed";
        throw error;
      }
      landmarker = created.landmarker;
      post({ type: "modelReady", delegate: created.delegate });
    }

    function errorText(error) {
      return error && error.message ? error.message : String(error);
    }

    // Carry the fractional frame deadline forward on iOS. Small timing
    // variations shouldn't cost an entire camera frame. Skip missed periods
    // after a stall instead of trying to process old frames.
    const toleranceMs = SCORING_FPS ? 1 : 0;
    function nextDeadline(now, deadline, period) {
      return SCORING_FPS && deadline > now - period ? deadline + period : now + period;
    }

    let cameraStopped = false;
    window.stopWorkoutCamera = function () {
      cameraStopped = true;
      video.srcObject?.getTracks().forEach(track => track.stop());
      video.srcObject = null;
    };

    function runPoseLoop(now) {
      if (cameraStopped) return;
      requestAnimationFrame(runPoseLoop);
      if (!landmarker || video.readyState < 2) {
        return;
      }
      if (now + toleranceMs < nextDetectAt || video.currentTime === lastVideoTime) {
        return;
      }

      lastVideoTime = video.currentTime;
      nextDetectAt = nextDeadline(now, nextDetectAt, DETECT_INTERVAL_MS);
      const startedAt = performance.now();
      let result = null;
      try {
        result = landmarker.detectForVideo(video, now);
      } catch (error) {
        post({
          type: "webError",
          message: error && error.message ? error.message : String(error)
        });
        return;
      }

      const inferenceMs = Math.round(performance.now() - startedAt);
      detectTimes.push(now);
      const localAiFps = recentFps(detectTimes, now, 3000);
      const landmarks = result && result.landmarks && result.landmarks[0]
        ? result.landmarks[0]
        : null;
      drawPose(landmarks);

      if (now + toleranceMs < nextPostAt) {
        return;
      }
      nextPostAt = nextDeadline(now, nextPostAt, POST_INTERVAL_MS);

      if (!landmarks) {
        post({
          type: "noPose",
          timestampMs: Date.now(),
          localAiFps,
          inferenceMs
        });
        return;
      }

      post({
        type: "pose",
        timestampMs: Date.now(),
        localAiFps,
        inferenceMs,
        landmarks: landmarks.map((landmark) => [
          landmark.x,
          landmark.y,
          visibilityOf(landmark)
        ])
      });
    }

    async function boot() {
      fitCanvas();
      // Camera and AI start together; each reports its own problem.
      const camera = startCamera().catch((error) => {
        post({ type: "webError", message: errorText(error) });
        throw error;
      });
      const model = startModel().catch((error) => {
        post({ type: "aiError", code: (error && error.code) || "failed", message: errorText(error) });
        throw error;
      });
      try {
        await Promise.all([camera, model]);
        requestAnimationFrame(runPoseLoop);
      } catch {
        // Already reported above.
      }
    }

    window.addEventListener("resize", fitCanvas);
    boot();
  </script>
</body>
</html>`;

const CHIP_TONES = {
    wait: { color: '#fbbf24', icon: 'hourglass-outline' },
    ready: { color: '#38bdf8', icon: 'scan-outline' },
    good: { color: '#22c55e', icon: 'checkmark-circle-outline' },
    warning: { color: '#fbbf24', icon: 'alert-circle-outline' },
    danger: { color: '#ef4444', icon: 'warning-outline' },
};

// The counters' own names for the phases, in words people know.
const PHASE_LABELS = {
    IDLE: 'Ready', STANDING: 'Standing', DESCENDING: 'Going down', DOWN: 'Down', ASCENDING: 'Going up', UP: 'Up',
    CLOSED: 'Closed', OPENING: 'Opening', OPEN: 'Open', CLOSING: 'Closing',
    LEFT_UP: 'Left up', LEFT_DOWN: 'Left down', RIGHT_UP: 'Right up', RIGHT_DOWN: 'Right down',
    PLANK: 'Plank', HOLDING: 'Holding', BROKEN: 'Hold lost',
};

/** The one status chip: what is happening now, in plain words. */
function getStatusChip({ isEnding, liveStatus, webStatus, formTone, isRunning, cameraReady, ai, aiReady, feedback }) {
    if (isEnding) {
        return { text: 'Saving…', ...CHIP_TONES.wait };
    }
    if (webStatus === 'error' && !cameraReady) {
        return { text: 'Camera problem', ...CHIP_TONES.danger };
    }
    if (cameraReady && !aiReady) {
        if (ai.phase === 'error') {
            return { text: "AI didn't load", ...CHIP_TONES.danger };
        }
        if (ai.phase === 'downloading' && ai.total > 0) {
            return { text: `Downloading AI ${Math.floor((ai.done / ai.total) * 100)}%`, ...CHIP_TONES.wait };
        }
        return { text: 'Getting the AI ready…', ...CHIP_TONES.wait };
    }
    if (liveStatus === 'error') {
        return { text: 'Connection problem', ...CHIP_TONES.danger };
    }
    const training = isRunning && (liveStatus === 'live' || liveStatus === 'demo');
    if (training) {
        if (/no person/i.test(feedback)) {
            return { text: "Can't see you", ...CHIP_TONES.danger };
        }
        if (formTone === 'idle') {
            return { text: 'Get into position', ...CHIP_TONES.ready };
        }
        if (formTone === 'danger') {
            return { text: 'Fix form', ...CHIP_TONES.danger };
        }
        if (formTone === 'warning') {
            return { text: 'Check your form', ...CHIP_TONES.warning };
        }
        return { text: 'Good form', ...CHIP_TONES.good };
    }
    if (liveStatus === 'connecting') {
        return { text: 'Connecting…', ...CHIP_TONES.wait };
    }
    if (liveStatus === 'paused') {
        return { text: 'Paused', ...CHIP_TONES.wait };
    }
    if (!cameraReady) {
        return { text: 'Starting camera…', ...CHIP_TONES.wait };
    }
    return { text: 'Ready, press Play', ...CHIP_TONES.ready };
}

function MiniMetric({ icon, label, value }) {
    return (
      <View style={styles.miniMetric}>
        <Ionicons name={icon} size={17} color="rgba(255,255,255,0.74)" />
        <View style={styles.miniMetricCopy}>
          <Text style={styles.miniMetricValue} numberOfLines={1}>{value}</Text>
          <Text style={styles.miniMetricLabel}>{label}</Text>
        </View>
      </View>
    );
}

function LiveTopHud({ exerciseName, difficulty, chip }) {
    return (
      <View style={styles.topHud} pointerEvents="none">
        <View
          style={[styles.sessionPill, { borderColor: chip.color }]}
          accessible
          accessibilityLabel={`${chip.text}. ${exerciseName || 'workout'}, ${difficulty || 'beginner'}`}
          accessibilityLiveRegion="polite"
          aria-live="polite"
          role="status"
        >
          <Ionicons name={chip.icon} size={18} color={chip.color} />
          <View style={styles.sessionCopy}>
            <Text style={styles.sessionStatus}>{chip.text}</Text>
            <Text style={styles.sessionName} numberOfLines={1}>
              {(exerciseName || 'workout').replace(/_/g, ' ')} · {difficulty || 'beginner'}
            </Text>
          </View>
        </View>
      </View>
    );
}

const AI_ERROR_TEXT = {
    stalled: 'The download stopped. Check your internet, then try again. Finished parts are kept.',
    offline: "Couldn't reach the internet. Connect, then try again. The AI only downloads once.",
    failed: "The AI couldn't start on this phone. Try again.",
};

function formatMb(bytes) {
    return (Number(bytes) / 1e6).toFixed(1);
}

/** Shown once the camera is on but the AI isn't ready yet, or failed. */
function AiStatusOverlay({ ai, onRetry }) {
    const isError = ai.phase === 'error';
    const isDownloading = ai.phase === 'downloading' && ai.total > 0;
    const pct = isDownloading ? Math.max(2, Math.min(100, Math.round((ai.done / ai.total) * 100))) : 0;
    const title = isError
        ? "The AI didn't load"
        : isDownloading ? 'Downloading the AI' : 'Getting the AI ready';
    const detail = isError
        ? (AI_ERROR_TEXT[ai.code] ?? AI_ERROR_TEXT.failed)
        : isDownloading
            ? `${formatMb(ai.done)} of ${formatMb(ai.total)} MB. First time only: after this, workouts start straight away.`
            : 'This takes a second.';
    return (
      <View pointerEvents="box-none" style={styles.cameraStatusWrap}>
        <View
          style={[styles.cameraStatusCard, styles.aiStatusCard]}
          accessible={!isError}
          accessibilityLabel={isError ? undefined : `${title}. ${detail}`}
          accessibilityLiveRegion="polite"
        >
          <Ionicons
            name={isError ? 'alert-circle-outline' : isDownloading ? 'cloud-download-outline' : 'hourglass-outline'}
            size={22}
            color={isError ? '#fca5a5' : '#bae6fd'}
          />
          <Text style={styles.cameraStatusTitle}>{title}</Text>
          <Text style={styles.cameraStatusText}>{detail}</Text>
          {isDownloading ? (
            <View style={styles.aiProgressTrack}>
              <View style={[styles.aiProgressFill, { width: `${pct}%` }]} />
            </View>
          ) : null}
          {isError ? (
            <Pressable
              onPress={onRetry}
              accessibilityRole="button"
              style={({ pressed }) => [styles.aiRetryButton, pressed && { opacity: 0.8 }]}
            >
              <Ionicons name="refresh" size={16} color="#04222B" />
              <Text style={styles.aiRetryText}>Try again</Text>
            </Pressable>
          ) : null}
        </View>
      </View>
    );
}

function CameraStatusOverlay({ webStatus, cameraReady }) {
    if (cameraReady || webStatus === 'camera' || webStatus === 'ready') {
        return null;
    }
    const isError = webStatus === 'error';
    return (
      <View pointerEvents="none" style={styles.cameraStatusWrap}>
        <View style={styles.cameraStatusCard}>
          <Ionicons
            name={isError ? 'videocam-off-outline' : 'videocam-outline'}
            size={22}
            color={isError ? '#fca5a5' : '#bae6fd'}
          />
          <Text style={styles.cameraStatusTitle}>
            {isError ? 'Camera unavailable' : 'Opening camera'}
          </Text>
          <Text style={styles.cameraStatusText}>
            {isError ? 'Check camera permission and reload.' : 'Your live preview will appear here.'}
          </Text>
        </View>
      </View>
    );
}

export function WorkoutLiveScreen() {
    const { currentSession } = useAppState();
    const focused = useIsFocused();
    const navigation = useNavigation();
    useEffect(() => navigation.addListener('beforeRemove', () => {
        revokeLiveConsent(currentSession);
    }), [navigation, currentSession]);
    const router = useRouter();
    useEffect(() => {
        if (!focused) revokeLiveConsent(currentSession);
    }, [focused, currentSession]);
    if (!focused || !hasLiveConsent(currentSession)) {
        return (
          <SafeAreaView>
            <Text>Live analysis requires consent for this workout.</Text>
            <PrimaryButton title="Workout setup" onPress={() => router.replace('/(app)/workout-setup')} />
          </SafeAreaView>
        );
    }
    return <ConsentedWorkout key={currentSession.sessionId} />;
}

function ConsentedWorkout() {
    // Nobody touches the phone during a set, so it would lock and stop the camera.
    // If the device refuses, the workout goes on without it.
    useEffect(() => {
        activateKeepAwakeAsync('workout').catch(() => {});
        return () => {
            deactivateKeepAwake('workout').catch(() => {});
        };
    }, []);
    const router = useRouter();
    const webViewRef = useRef(null);
    const streamRef = useRef(null);
    const wsRef = useRef(null);
    const poseInFlightRef = useRef(0);
    const isRunningRef = useRef(false);
    const currentSessionIdRef = useRef(null);
    const metricsRef = useRef(null);
    const lastLandmarkSentAtRef = useRef(0);
    const lastUiUpdateAtRef = useRef(0);
    const lastNoPoseNoticeAtRef = useRef(0);
    const lastSpokenAtRef = useRef(0);
    const lastVoiceKeyRef = useRef(null);
    const isVoiceEnabledRef = useRef(true);
    const formToneRef = useRef('idle');
    const latestEndedSummaryRef = useRef(null);
    const pendingEndResolveRef = useRef(null);
    const startTimerRef = useRef(null);
    const [isRunning, setIsRunning] = useState(false);
    const [isDemoMode, setIsDemoMode] = useState(false);
    const [liveStatus, setLiveStatus] = useState('idle');
    const [webStatus, setWebStatus] = useState('loading');
    // The on-device AI: loading | downloading | starting | ready | error.
    const [ai, setAi] = useState({ phase: 'loading', done: 0, total: 0, code: null });
    // Changing the key reloads the camera page, for "Try again".
    const [webViewKey, setWebViewKey] = useState(0);
    const [isLeaveOpen, setIsLeaveOpen] = useState(false);
    const [cameraStopped, setCameraStopped] = useState(false);
    const [isEnding, setIsEnding] = useState(false);
    const endingRef = useRef(false);
    const {
        authUser,
        authTokens,
        currentSession,
        updateMetrics,
        finishWorkout,
        latestError,
        clearError,
        setLatestError,
        themeMode,
    } = useAppState();
    const dialogColors = getThemeColors(themeMode);

    const liveMetrics = useLiveMetrics();
    // Before a session exists the store still holds its idle defaults, so keep
    // the screen's own "press play" placeholder for that case.
    const metrics = useMemo(() => (currentSession ? liveMetrics : null) ?? {
        count: 0,
        rawCount: 0,
        measurementType: currentSession?.config?.measurementType,
        measurementLabel: currentSession?.config?.metricLabel,
        state: 'idle',
        angle: 180,
        feedback: 'Press Play when your full body is visible.',
        progress: 0,
        formName: 'Correct',
        formConfidence: null,
        formSource: null,
        confidence: 0,
    }, [liveMetrics, currentSession]);

    const exerciseName = currentSession?.config?.exerciseName ?? 'squat';
    const difficulty = currentSession?.config?.difficulty ?? 'beginner';
    const exerciseMeta = getExerciseMetadata(exerciseName);
    const metricLabel = metrics.measurementLabel
        || currentSession?.config?.metricLabel
        || exerciseMeta.metricLabel;
    const primaryValue = Number.isFinite(Number(metrics.count)) ? Math.round(Number(metrics.count)) : 0;
    const progressPct = clampPercent(Number(metrics.progress ?? 0) * 100);
    const targetValue = Number(currentSession?.config?.targetReps ?? 0);
    // Before the first Play, say where to stand for this exercise.
    const message = isEnding
        ? 'Saving your workout…'
        : liveStatus === 'idle' ? `${exerciseMeta.cameraTip} Then press Play.` : metrics.feedback;
    const formTone = useMemo(() => getFormTone(metrics, liveStatus, webStatus), [metrics, liveStatus, webStatus]);
    const toneMeta = FORM_TONE_META[formTone] ?? FORM_TONE_META.idle;
    const progressColor = toneMeta.color;
    const shouldForceMock = process.env.EXPO_PUBLIC_USE_MOCK_STREAM === 'true';
    // The mock-stream build has no real camera feed, so count the camera as ready.
    const cameraReady = shouldForceMock || webStatus === 'camera' || webStatus === 'ready';
    const aiReady = shouldForceMock || ai.phase === 'ready';
    const isConnecting = liveStatus === 'connecting';
    const chip = getStatusChip({ isEnding, liveStatus, webStatus, formTone, isRunning, cameraReady, ai, aiReady, feedback: metrics.feedback });
    const poseHtml = useMemo(
        () => POSE_WEBVIEW_HTML.replace('__AI_DELEGATE__', Platform.OS === 'android' ? 'CPU' : 'GPU'),
        [],
    );
    const retryAi = () => {
        setAi({ phase: 'loading', done: 0, total: 0, code: null });
        setWebStatus('loading');
        clearError();
        setWebViewKey((key) => key + 1);
    };

    useEffect(() => {
        isRunningRef.current = isRunning;
    }, [isRunning]);

    useEffect(() => {
        currentSessionIdRef.current = currentSession?.sessionId ?? null;
    }, [currentSession?.sessionId]);

    useEffect(() => {
        metricsRef.current = metrics;
    }, [metrics]);

    useEffect(() => {
        formToneRef.current = formTone;
        webViewRef.current?.postMessage(JSON.stringify({ type: 'overlayTone', tone: formTone }));
    }, [formTone]);

    useEffect(() => () => {
        isRunningRef.current = false;
        clearTimeout(startTimerRef.current);
        streamRef.current?.stop();
        wsRef.current?.close();
        Speech.stop();
    }, []);

    const stopStreaming = useCallback(() => {
        streamRef.current?.stop();
        streamRef.current = null;
        poseInFlightRef.current = 0;
    }, []);

    const beginMockStreaming = useCallback((reason) => {
        stopStreaming();
        setIsDemoMode(true);
        setLiveStatus('demo');
        setIsRunning(true);
        if (reason) {
            setLatestError(reason);
        }
        streamRef.current = createMockWorkoutStream((next) => updateMetrics(next));
    }, [setLatestError, stopStreaming, updateMetrics]);

    const speakVoiceCue = useCallback((voice) => {
        const text = typeof voice?.text === 'string' ? voice.text.trim() : '';
        if (!text || !isVoiceEnabledRef.current) {
            return;
        }

        const now = Date.now();
        const voiceKey = voice?.label || text;
        if (
            voiceKey === lastVoiceKeyRef.current &&
            now - lastSpokenAtRef.current < SAME_VOICE_CUE_COOLDOWN_MS
        ) {
            return;
        }
        if (now - lastSpokenAtRef.current < VOICE_CUE_COOLDOWN_MS) {
            return;
        }

        lastVoiceKeyRef.current = voiceKey;
        lastSpokenAtRef.current = now;
        Speech.stop();
        Speech.speak(text, {
            language: 'en-US',
            pitch: 1,
            rate: 0.95,
        });
    }, []);

    const handleLiveError = useCallback((message) => {
        if (shouldForceMock) {
            beginMockStreaming(message || 'Using demo metrics (EXPO_PUBLIC_USE_MOCK_STREAM).');
            return;
        }
        setLatestError(message || 'Live tracking lost connection. Check your internet and try again.');
        setLiveStatus('error');
        setIsRunning(false);
        stopStreaming();
    }, [beginMockStreaming, setLatestError, shouldForceMock, stopStreaming]);

    const sendPoseLandmarks = useCallback((payload) => {
        const sessionId = currentSessionIdRef.current;
        const socket = wsRef.current;
        const now = Date.now();
        if (!hasLiveConsent(currentSession) || !isRunningRef.current || !socket || !sessionId || !Array.isArray(payload.landmarks)) {
            return;
        }
        if (now - lastLandmarkSentAtRef.current < LANDMARK_SEND_INTERVAL_MS) {
            return;
        }
        if (now - lastLandmarkSentAtRef.current >= POSE_IN_FLIGHT_TIMEOUT_MS) {
            // Nothing came back for a while: assume the outstanding poses were
            // dropped rather than blocking the stream forever.
            poseInFlightRef.current = 0;
        }
        if (poseInFlightRef.current >= MAX_POSE_IN_FLIGHT) {
            return;
        }

        const sent = socket.send({
            type: 'pose',
            sessionId,
            landmarks: payload.landmarks,
            timestampMs: payload.timestampMs || now,
            clientInferenceMs: payload.inferenceMs,
        });
        if (!sent) {
            return;
        }

        poseInFlightRef.current += 1;
        lastLandmarkSentAtRef.current = now;
    }, [currentSession]);

    const handleWebViewMessage = useCallback((event) => {
        let payload = null;
        try {
            payload = JSON.parse(event.nativeEvent.data);
        } catch {
            return;
        }

        const now = Date.now();
        switch (payload.type) {
            case 'cameraReady':
                setWebStatus('camera');
                break;
            case 'aiStatus':
                setAi({ phase: payload.phase, done: Number(payload.done) || 0, total: Number(payload.total) || 0, code: null });
                break;
            case 'modelReady':
                setAi({ phase: 'ready', done: 0, total: 0, code: null });
                break;
            case 'aiError':
                setAi({ phase: 'error', done: 0, total: 0, code: payload.code || 'failed' });
                break;
            case 'pose':
                setWebStatus('ready');
                sendPoseLandmarks(payload);
                break;
            case 'noPose':
                if (isRunningRef.current && now - lastNoPoseNoticeAtRef.current > 700) {
                    lastNoPoseNoticeAtRef.current = now;
                    updateMetrics({
                        ...metricsRef.current,
                        feedback: 'No person detected - step back so your full body is in frame.',
                    });
                }
                break;
            case 'webError':
                setWebStatus('error');
                setLatestError(payload.message || 'Camera AI view failed.');
                break;
            default:
                break;
        }
    }, [sendPoseLandmarks, setLatestError, updateMetrics]);

    // Play carries on with the reps done so far; Restart begins again at 0.
    const start = async ({ resume }) => {
        clearError();
        latestEndedSummaryRef.current = null;
        if (resume && liveStatus === 'paused' && wsRef.current?.isOpen()) {
            setLiveStatus('live');
            setIsRunning(true);
            return;
        }
        setIsDemoMode(false);
        setLiveStatus('connecting');
        stopStreaming();

        if (shouldForceMock) {
            beginMockStreaming('Demo mode enabled (EXPO_PUBLIC_USE_MOCK_STREAM=true).');
            return;
        }
        if (!authTokens?.accessToken || !currentSession?.sessionId) {
            setLatestError('Start a workout from Workout setup first (sign in required).');
            setLiveStatus('error');
            return;
        }

        // Restart: drop the previous connection instead of leaving it open.
        wsRef.current?.close();
        wsRef.current = null;
        clearTimeout(startTimerRef.current);

        const liveSocket = createLiveSessionSocket({
            accessToken: authTokens.accessToken,
            onStarted: () => {
                clearTimeout(startTimerRef.current);
                setIsDemoMode(false);
                setLiveStatus('live');
                setIsRunning(true);
            },
            onMetrics: (payload) => {
                const now = Date.now();
                // Before the display limit below: a cue is only sent once.
                speakVoiceCue(payload.voice);
                poseInFlightRef.current = Math.max(0, poseInFlightRef.current - 1);
                const nextMetrics = {
                    count: payload.count,
                    rawCount: payload.rawCount ?? payload.count,
                    measurementType: payload.measurementType || currentSession?.config?.measurementType,
                    measurementLabel: payload.measurementLabel || currentSession?.config?.metricLabel,
                    holdDurationSec: payload.holdDurationSec,
                    totalHoldTimeSec: payload.totalHoldTimeSec,
                    bestHoldSec: payload.bestHoldSec,
                    completedHolds: payload.completedHolds,
                    state: payload.state,
                    angle: Number(payload.angle ?? 180),
                    feedback: payload.feedback || 'Keep going.',
                    progress: Number(payload.progress ?? 0),
                    formName: payload.formName || 'Correct',
                    formConfidence: Number.isFinite(Number(payload.formConfidence))
                        ? Number(payload.formConfidence)
                        : null,
                    formProbabilities: payload.formProbabilities || null,
                    formSource: payload.formSource || null,
                    confidence: Number(payload.confidence ?? 0),
                };
                const previousMetrics = metricsRef.current || {};
                const countChanged = Number(nextMetrics.rawCount ?? nextMetrics.count) !== Number(
                    previousMetrics.rawCount ?? previousMetrics.count ?? 0,
                );
                const phaseChanged = String(nextMetrics.state || '') !== String(previousMetrics.state || '');
                if (!countChanged && !phaseChanged && now - lastUiUpdateAtRef.current < UI_UPDATE_INTERVAL_MS) {
                    return;
                }
                lastUiUpdateAtRef.current = now;
                updateMetrics(nextMetrics);
            },
            onNoPose: () => {
                poseInFlightRef.current = Math.max(0, poseInFlightRef.current - 1);
                updateMetrics({
                    ...metricsRef.current,
                    feedback: 'No person detected - step back so your full body is in frame.',
                });
            },
            onEnded: (payload) => {
                latestEndedSummaryRef.current = payload.summary || null;
                pendingEndResolveRef.current?.(latestEndedSummaryRef.current);
                pendingEndResolveRef.current = null;
            },
            onError: (message) => {
                if (!hasLiveConsent(currentSession)) return;
                poseInFlightRef.current = 0;
                handleLiveError(message);
            },
        });

        try {
            await liveSocket.connect();
            if (!hasLiveConsent(currentSession) || !webViewRef.current) {
                liveSocket.close();
                return;
            }
            wsRef.current = liveSocket;
            const sent = liveSocket.send({
                type: 'start',
                resume,
                poseFps: Platform.OS === 'ios' ? IOS_SCORING_FPS : undefined,
                sessionId: currentSession.sessionId,
                exerciseName: currentSession.config.exerciseName,
                difficulty: currentSession.config.difficulty || 'beginner',
                targetSets: currentSession.config.targetSets || 1,
                targetReps: currentSession.config.targetReps || 1,
                externalLoadKg: currentSession.config.externalLoadKg ?? 0,
                bodyWeightKg: currentSession.config.readinessContext?.bodyWeightKg ?? null,
            });
            if (!sent) {
                throw new Error('Unable to initialize live workout.');
            }
            // Connected but the server never confirms: don't stay on "Connecting…".
            startTimerRef.current = setTimeout(() => {
                if (wsRef.current === liveSocket) {
                    wsRef.current = null;
                    liveSocket.close();
                    handleLiveError(LIVE_TIMEOUT_MESSAGE);
                }
            }, 15000);
        } catch (error) {
            wsRef.current = null;
            liveSocket.close();
            if (!hasLiveConsent(currentSession)) return;
            handleLiveError(error?.message || 'Could not connect to live workout server.');
        }
    };

    const pause = () => {
        stopStreaming();
        Speech.stop();
        setIsRunning(false);
        setLiveStatus((prev) => (prev === 'live' || prev === 'demo' ? 'paused' : prev));
    };

    const stopCamera = () => {
        isRunningRef.current = false;
        webViewRef.current?.injectJavaScript('window.stopWorkoutCamera?.(); true;');
        setCameraStopped(true);
    };

    const leaveWorkout = () => {
        revokeLiveConsent(currentSession);
        stopCamera();
        stopStreaming();
        Speech.stop();
        setIsRunning(false);
        setLiveStatus('idle');
        wsRef.current?.close();
        wsRef.current = null;
        if (typeof router.canGoBack === 'function' && router.canGoBack()) {
            router.back();
            return;
        }
        router.replace('/(app)/(tabs)');
    };

    // Leaving mid-workout used to drop the set without a word. Ask first once
    // the workout has started or counted anything; before that, just leave.
    const hasStarted = isRunning || primaryValue > 0;
    const isHold = (metrics.measurementType || exerciseMeta.measurementType) === 'hold';
    const doneText = isHold
        ? `${primaryValue} ${primaryValue === 1 ? 'second' : 'seconds'}`
        : `${primaryValue} ${primaryValue === 1 ? 'rep' : 'reps'}`;

    const requestLeave = () => {
        if (isEnding) {
            return;
        }
        if (!hasStarted) {
            leaveWorkout();
            return;
        }
        setIsLeaveOpen(true);
    };

    const keepGoing = () => setIsLeaveOpen(false);

    const leaveWithoutSaving = () => {
        setIsLeaveOpen(false);
        leaveWorkout();
    };

    const saveAndFinish = () => {
        setIsLeaveOpen(false);
        endSession();
    };

    // Ending with nothing counted would save an empty workout, so that is leaving.
    const requestEnd = () => (primaryValue > 0 ? endSession() : requestLeave());

    const restart = () => {
        if (primaryValue === 0) {
            start({ resume: false });
            return;
        }
        confirmAction('Start again from 0?', `The ${doneText} so far won't be saved.`, 'Start again', () => start({ resume: false }));
    };

    const requestLeaveRef = useRef(requestLeave);
    requestLeaveRef.current = requestLeave;
    useEffect(() => {
        const sub = BackHandler.addEventListener('hardwareBackPress', () => {
            requestLeaveRef.current();
            return true;
        });
        return () => sub.remove();
    }, []);

    const endSession = async () => {
        if (endingRef.current) return;
        endingRef.current = true;
        setIsEnding(true);
        stopCamera();
        stopStreaming();
        Speech.stop();
        setIsRunning(false);
        setLiveStatus('idle');
        try {
            let endedSummary = latestEndedSummaryRef.current;
            if (wsRef.current && currentSession?.sessionId) {
                const ackPromise = new Promise((resolve) => {
                    const timer = setTimeout(() => {
                        pendingEndResolveRef.current = null;
                        resolve(latestEndedSummaryRef.current);
                    }, 1500);
                    pendingEndResolveRef.current = (summary) => {
                        clearTimeout(timer);
                        resolve(summary);
                    };
                });
                if (!wsRef.current.send({ type: 'end', sessionId: currentSession.sessionId })) {
                    pendingEndResolveRef.current?.(latestEndedSummaryRef.current);
                    pendingEndResolveRef.current = null;
                }
                endedSummary = await ackPromise;
            }
            const saved = await finishWorkout({ endedSummary });
            if (!saved) return; // The error is shown with End available for retry.
            wsRef.current?.close();
            wsRef.current = null;
            router.replace('/(app)/session-summary');
        } catch (error) {
            setLatestError(error?.message || "Couldn't save this workout. Try again.");
        } finally {
            endingRef.current = false;
            setIsEnding(false);
        }
    };
    return (
      <View style={styles.root} role="main">
        {!cameraStopped ? <WebView
          ref={webViewRef}
          style={styles.webView}
          key={webViewKey}
          source={{ html: poseHtml, baseUrl: POSE_AI_BASE_URL }}
          originWhitelist={['*']}
          onShouldStartLoadWithRequest={({ url }) =>
            url === 'about:blank' || url === POSE_AI_BASE_URL || url === POSE_AI_BASE_URL + '/'}
          javaScriptEnabled
          domStorageEnabled
          allowsInlineMediaPlayback
          mediaPlaybackRequiresUserAction={false}
          mediaCapturePermissionGrantType={'grantIfSameHostElseDeny'}
          mixedContentMode="always"
          onMessage={handleWebViewMessage}
          onLoadEnd={() => {
              webViewRef.current?.postMessage(JSON.stringify({
                  type: 'overlayTone',
                  tone: formToneRef.current,
              }));
          }}
          onError={(event) => {
              setWebStatus('error');
              setLatestError(event.nativeEvent.description || 'Camera AI view failed.');
          }}
        /> : null}

        <SafeAreaView pointerEvents="box-none" style={styles.overlay}>
          <View pointerEvents="box-none" style={styles.topOverlay}>
            {isDemoMode ? (
              <View style={styles.demoStrip}>
                <Text style={styles.demoStripText}>Demo metrics - not connected to live AI frames</Text>
              </View>
            ) : null}

            <Pressable accessibilityRole="button" accessibilityLabel="Stop camera and withdraw consent" disabled={isEnding || cameraStopped} onPress={() => {
                void withdrawLiveAnalysis(authUser?.id);
                leaveWorkout();
            }}
              style={{ alignSelf: 'flex-end', backgroundColor: '#16191f', padding: 11, borderRadius: 14 }}>
              <Text style={{ color: '#fff', fontWeight: '700' }}>Stop camera</Text>
            </Pressable>
            <View style={styles.liveTopRow}>
              <Pressable
                accessibilityLabel="Leave workout"
                accessibilityRole="button"
                onPress={requestLeave}
                style={({ pressed }) => [styles.liveBackButton, pressed && styles.liveBackButtonPressed]}
              >
                <Ionicons name="chevron-back" size={23} color="#fff" />
              </Pressable>
              <View style={styles.liveTopHudWrap}>
                <LiveTopHud
                  exerciseName={exerciseMeta.label || exerciseName}
                  difficulty={difficulty}
                  chip={chip}
                />
              </View>
            </View>
          </View>

          {!cameraStopped ? <CameraStatusOverlay webStatus={webStatus} cameraReady={cameraReady} /> : null}
          {!cameraStopped && cameraReady && !aiReady ? <AiStatusOverlay ai={ai} onRetry={retryAi} /> : null}

          <View pointerEvents="box-none" style={styles.bottomOverlay}>
            <View style={[styles.bottomPanel, { borderColor: toneMeta.border }]}>
              {message ? (
                <View
                  style={[styles.feedbackCard, { backgroundColor: toneMeta.soft, borderColor: toneMeta.border }]}
                  accessibilityLiveRegion="polite"
                  aria-live="polite"
                >
                  <Ionicons name={toneMeta.icon} size={18} color={toneMeta.color} aria-hidden />
                  <Text style={[styles.feedbackText, { color: toneMeta.color }]} numberOfLines={3}>
                    {message}
                  </Text>
                </View>
              ) : null}

              <View style={styles.mainMetricRow}>
                <View
                  style={styles.repBlock}
                  accessible
                  accessibilityLabel={`${primaryValue} ${metricLabel.toLowerCase()}${targetValue > 0 ? ` of ${targetValue}` : ''}`}
                  accessibilityLiveRegion="polite"
                  aria-live="polite"
                >
                  <Text style={styles.repLabel}>{metricLabel}</Text>
                  <Text style={styles.repValue}>{primaryValue}</Text>
                  <Text style={styles.repTarget} numberOfLines={1}>
                    {targetValue > 0 ? `Target ${targetValue} ${metricLabel.toLowerCase()}` : 'No target set'}
                  </Text>
                </View>
                <View style={styles.sideMetrics}>
                  <MiniMetric icon="body-outline" label="Phase" value={PHASE_LABELS[String(metrics.state).toUpperCase()] ?? 'Ready'} />
                  <MiniMetric
                    icon="analytics-outline"
                    label="Angle"
                    value={`${Number(metrics.angle ?? 0).toFixed(0)}°`}
                  />
                </View>
              </View>

              <View style={styles.progressHeader}>
                <Text style={styles.progressText}>{isHold ? 'Hold progress' : 'Rep progress'}</Text>
                <Text style={[styles.progressText, { color: progressColor }]}>{progressPct}%</Text>
              </View>
              <View style={styles.progressTrack}>
                <View
                  style={[
                      styles.progressFill,
                      { width: `${progressPct}%`, backgroundColor: progressColor },
                  ]}
                />
              </View>

              {latestError ? <Text style={styles.errorText} numberOfLines={2}>{latestError}</Text> : null}

              <View style={styles.controls}>
                <Pressable
                  style={[styles.controlButton, (cameraStopped || !aiReady || isConnecting) && styles.controlButtonDisabled]}
                  onPress={() => (isRunning ? restart() : start({ resume: true }))}
                  disabled={cameraStopped || !aiReady || isConnecting}
                  accessibilityRole="button"
                  accessibilityLabel={isConnecting ? 'Connecting' : isRunning ? 'Restart' : 'Play'}
                  accessibilityState={{ disabled: cameraStopped || !aiReady || isConnecting, busy: isConnecting }}
                >
                  <Ionicons name={isConnecting ? 'hourglass-outline' : isRunning ? 'refresh' : 'play'} size={16} color={colors.textPrimary} />
                  <Text style={styles.controlText}>{isConnecting ? 'Connecting…' : isRunning ? 'Restart' : 'Play'}</Text>
                </Pressable>
                <Pressable
                  style={[styles.controlButton, !isRunning && styles.controlButtonDisabled]}
                  onPress={pause}
                  disabled={!isRunning}
                  accessibilityRole="button"
                  accessibilityState={{ disabled: !isRunning }}
                >
                  <Ionicons name="pause" size={16} color={colors.textPrimary} />
                  <Text style={styles.controlText}>Pause</Text>
                </Pressable>
                <Pressable
                  style={[styles.controlButton, styles.controlButtonDanger, isEnding && styles.controlButtonDisabled]}
                  onPress={requestEnd}
                  disabled={isEnding}
                  accessibilityRole="button"
                  accessibilityLabel="End workout"
                  accessibilityState={{ disabled: isEnding, busy: isEnding }}
                >
                  <Ionicons name="stop" size={16} color="#fff" />
                  <Text style={[styles.controlText, styles.controlTextDanger]}>{isEnding ? 'Saving...' : 'End'}</Text>
                </Pressable>
              </View>
            </View>
          </View>
        </SafeAreaView>

        <Modal
          visible={isLeaveOpen}
          aria-label="End workout?"
          transparent
          animationType="fade"
          onRequestClose={keepGoing}
        >
          <View style={styles.modalBackdrop}>
            <View
              accessibilityViewIsModal
              style={[styles.modalCard, { backgroundColor: dialogColors.surface, borderColor: dialogColors.border }]}
            >
              <Text accessibilityRole="header" style={[styles.modalTitle, { color: dialogColors.textPrimary }]}>
                End workout?
              </Text>
              <Text style={[styles.modalCopy, { color: dialogColors.textSecondary }]}>
                {primaryValue > 0
                    ? `You've done ${doneText}. Save this workout to your history, or leave without saving.`
                    : `You haven't done any ${isHold ? 'seconds' : 'reps'} yet. Leave now to stop tracking.`}
              </Text>
              <View style={styles.modalActions}>
                {primaryValue > 0 ? (
                  <PrimaryButton title="Save and finish" icon="checkmark-outline" onPress={saveAndFinish} />
                ) : null}
                <PrimaryButton title="Keep going" variant="secondary" onPress={keepGoing} />
                <PrimaryButton
                  title="Leave without saving"
                  variant="ghost"
                  onPress={leaveWithoutSaving}
                  textStyle={{ color: dialogColors.danger }}
                />
              </View>
            </View>
          </View>
        </Modal>
      </View>
    );
}

const styles = StyleSheet.create({
    root: {
        flex: 1,
        backgroundColor: '#000',
        overflow: 'hidden',
    },
    webView: {
        ...StyleSheet.absoluteFillObject,
        backgroundColor: '#000',
    },
    overlay: {
        ...StyleSheet.absoluteFillObject,
        justifyContent: 'space-between',
        paddingHorizontal: 10,
        paddingTop: 6,
        paddingBottom: 6,
    },
    topOverlay: {
        gap: 6,
    },
    bottomOverlay: {
        width: '100%',
    },
    liveTopRow: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 8,
    },
    liveBackButton: {
        width: 44,
        height: 44,
        borderRadius: 8,
        borderWidth: 1,
        borderColor: 'rgba(255,255,255,0.18)',
        backgroundColor: 'rgba(3, 7, 18, 0.46)',
        alignItems: 'center',
        justifyContent: 'center',
    },
    liveBackButtonPressed: { opacity: 0.78 },
    liveTopHudWrap: { flex: 1, minWidth: 0 },
    topHud: {
        flexDirection: 'row',
        justifyContent: 'space-between',
        alignItems: 'center',
        gap: 10,
    },
    sessionPill: {
        flex: 1,
        minHeight: 44,
        flexDirection: 'row',
        alignItems: 'center',
        gap: 8,
        backgroundColor: 'rgba(3, 7, 18, 0.46)',
        borderRadius: 999,
        paddingVertical: 6,
        paddingHorizontal: 10,
        borderWidth: 1,
        borderColor: 'rgba(255,255,255,0.18)',
    },
    sessionCopy: { flex: 1, minWidth: 0 },
    sessionStatus: {
        color: '#fff',
        fontSize: 15,
        fontWeight: '800',
    },
    sessionName: {
        color: 'rgba(255,255,255,0.82)',
        fontSize: 12,
        textTransform: 'capitalize',
        fontWeight: '700',
        marginTop: 1,
    },
    bottomPanel: {
        backgroundColor: 'rgba(3, 7, 18, 0.58)',
        borderRadius: 8,
        borderWidth: 1,
        padding: 10,
        gap: 8,
        shadowColor: '#000',
        shadowOpacity: 0.24,
        shadowRadius: 14,
        shadowOffset: { width: 0, height: 8 },
        elevation: 8,
    },
    cameraStatusWrap: {
        position: 'absolute',
        left: 18,
        right: 18,
        top: '35%',
        alignItems: 'center',
        justifyContent: 'center',
    },
    cameraStatusCard: {
        maxWidth: 260,
        borderRadius: 8,
        borderWidth: 1,
        borderColor: 'rgba(255,255,255,0.16)',
        backgroundColor: 'rgba(3, 7, 18, 0.68)',
        paddingVertical: 12,
        paddingHorizontal: 14,
        alignItems: 'center',
        gap: 5,
    },
    aiStatusCard: { maxWidth: 300, paddingVertical: 14, gap: 8 },
    aiProgressTrack: {
        alignSelf: 'stretch',
        height: 6,
        borderRadius: 3,
        backgroundColor: 'rgba(255,255,255,0.18)',
        overflow: 'hidden',
    },
    aiProgressFill: { height: 6, borderRadius: 3, backgroundColor: '#38bdf8' },
    aiRetryButton: {
        marginTop: 4,
        minHeight: 44,
        paddingHorizontal: 18,
        borderRadius: 8,
        backgroundColor: '#2DD4BF',
        flexDirection: 'row',
        alignItems: 'center',
        gap: 6,
    },
    aiRetryText: { color: '#04222B', fontSize: 14, fontWeight: '900' },
    cameraStatusTitle: {
        color: '#fff',
        fontSize: 14,
        fontWeight: '900',
    },
    cameraStatusText: {
        color: 'rgba(255,255,255,0.68)',
        fontSize: 12,
        fontWeight: '700',
        textAlign: 'center',
    },
    mainMetricRow: {
        flexDirection: 'row',
        gap: 10,
        alignItems: 'stretch',
    },
    repBlock: {
        flex: 1.2,
        justifyContent: 'center',
        minWidth: 0,
    },
    repLabel: {
        color: 'rgba(255,255,255,0.68)',
        fontSize: 11,
        fontWeight: '800',
    },
    repValue: {
        color: '#fff',
        fontSize: 50,
        lineHeight: 54,
        fontWeight: '900',
    },
    repTarget: {
        color: 'rgba(255,255,255,0.64)',
        fontSize: 11,
        fontWeight: '800',
    },
    sideMetrics: {
        width: 118,
        gap: 6,
    },
    miniMetric: {
        flex: 1,
        minHeight: 42,
        borderRadius: 8,
        backgroundColor: 'rgba(15, 23, 42, 0.72)',
        borderWidth: 1,
        borderColor: 'rgba(255,255,255,0.1)',
        paddingHorizontal: 8,
        flexDirection: 'row',
        alignItems: 'center',
        gap: 7,
    },
    miniMetricCopy: { flex: 1, minWidth: 0 },
    miniMetricValue: {
        color: '#fff',
        fontSize: 12,
        fontWeight: '900',
        textTransform: 'capitalize',
    },
    miniMetricLabel: {
        color: 'rgba(255,255,255,0.56)',
        fontSize: 9,
        fontWeight: '800',
        marginTop: 1,
    },
    progressHeader: {
        flexDirection: 'row',
        justifyContent: 'space-between',
        alignItems: 'center',
    },
    progressText: {
        color: 'rgba(255,255,255,0.78)',
        fontSize: 11,
        fontWeight: '800',
    },
    progressTrack: {
        height: 7,
        backgroundColor: 'rgba(148, 163, 184, 0.28)',
        borderRadius: 4,
        overflow: 'hidden',
    },
    progressFill: { height: '100%', borderRadius: 4 },
    feedbackCard: {
        borderWidth: 1,
        borderRadius: 8,
        paddingVertical: 8,
        paddingHorizontal: 10,
        flexDirection: 'row',
        alignItems: 'flex-start',
        gap: 8,
    },
    feedbackText: {
        flex: 1,
        fontSize: 14,
        lineHeight: 19,
        fontWeight: '800',
    },
    demoStrip: {
        backgroundColor: 'rgba(251, 191, 36, 0.92)',
        borderRadius: 8,
        padding: 8,
        marginBottom: 6,
    },
    demoStripText: { color: '#111', fontSize: 12, fontWeight: '700', textAlign: 'center' },
    controls: {
        flexDirection: 'row',
        justifyContent: 'center',
        gap: 8,
    },
    controlButton: {
        flex: 1,
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'center',
        gap: 6,
        minHeight: 44,
        backgroundColor: 'rgba(30, 41, 59, 0.92)',
        borderWidth: 1,
        borderColor: 'rgba(255,255,255,0.22)',
        paddingHorizontal: 10,
        borderRadius: 8,
    },
    controlButtonDisabled: { opacity: 0.55 },
    controlButtonDanger: {
        backgroundColor: 'rgba(220, 38, 38, 0.92)',
        borderColor: 'rgba(255,255,255,0.28)',
    },
    controlText: { color: colors.textPrimary, fontSize: 13, fontWeight: '800' },
    controlTextDanger: { color: '#fff' },
    errorText: { color: '#fca5a5', fontSize: 12, textAlign: 'center' },
    modalBackdrop: {
        flex: 1,
        backgroundColor: 'rgba(0, 0, 0, 0.6)',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 20,
    },
    modalCard: {
        width: '100%',
        maxWidth: 420,
        borderRadius: 12,
        borderWidth: 1,
        padding: 18,
        gap: 14,
    },
    modalTitle: { fontSize: 18, fontWeight: '900' },
    modalCopy: { fontSize: 14, lineHeight: 20, fontWeight: '600' },
    modalActions: { gap: 10 },
});
