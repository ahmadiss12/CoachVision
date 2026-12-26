import { Ionicons, MaterialCommunityIcons } from '@expo/vector-icons';
import { Image } from 'expo-image';
import { useLocalSearchParams, useRouter } from 'expo-router';
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AccessibilityInfo, BackHandler, Modal, Platform, Pressable, ScrollView, StyleSheet, Text, TextInput, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { LEGAL_PAGES, openLegalPage } from '../services/legal-pages';
import { canUseLiveAnalysis, rememberLiveAnalysis } from '../services/live-permission';
import { grantLiveConsent, readinessAnswers } from '../services/workout-privacy';
import { AiPrefetch } from '../components/AiPrefetch';
import { LockedNotice } from '../components/LockedNotice';
import { PlanTag } from '../components/PlanTag';
import { PrimaryButton } from '../components/PrimaryButton';
import { ScreenHeader } from '../components/ScreenHeader';
import { getExerciseMetadata, supportsExternalLoad } from '../constants/exercise-metadata';
import {
    buildSuggestedRepTarget,
    fatigueHeadline,
    findLatestSessionForExercise,
} from '../services/fatigue-plan';
import { toPlainDigits } from '../services/number-input';
import { useAppState } from '../state/app-state';
import { usePlan } from '../state/use-plan';
import { getThemeColors } from '../theme/colors';
const exercises = [
    { id: 'squat', label: 'Squat', image: require('@/images/squat.jpg') },
    { id: 'pushup', label: 'Push-up', image: require('@/images/pushup.jpg') },
    { id: 'lunge', label: 'Lunge', image: require('@/images/lunge.jpg') },
    { id: 'deadlift', label: 'Deadlift', image: require('@/images/deadlift.jpg') },
    { id: 'plank', label: 'Plank', image: require('@/images/plank.jpg') },
    { id: 'bicep_curl', label: 'Bicep curl', image: require('@/images/bicep_curl.jpg') },
    { id: 'shoulder_press', label: 'Shoulder press', image: require('@/images/shoulder_press.jpg') },
    { id: 'situp', label: 'Sit-up', image: require('@/images/situp.jpg') },
    { id: 'jumping_jack', label: 'Jumping jack', image: require('@/images/jumping_jack.jpg') },
    { id: 'high_knees', label: 'High knees', image: require('@/images/high_knees.jpg') },
    { id: 'mountain_climber', label: 'Mountain climber', image: require('@/images/mountain_climber.jpg') },
    { id: 'wall_sit', label: 'Wall sit', image: require('@/images/wall_sit.jpg') },
];
const difficulties = [
    { id: 'beginner', label: 'Beginner', hint: 'More forgiving form check', icon: 'leaf-outline' },
    { id: 'intermediate', label: 'Intermediate', hint: 'Standard form check', icon: 'speedometer-outline' },
    { id: 'advanced', label: 'Advanced', hint: 'Strict form check', icon: 'flame-outline' },
];
const GRID_GAP = 12;
const H_PADDING = 20;
const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
const chunk = (items, size) => items.reduce((rows, item, index) => {
    if (index % size === 0) {
        rows.push([]);
    }
    rows[rows.length - 1].push(item);
    return rows;
}, []);

function ReadinessStepper({ label, name, value, spokenValue, now, min, max, onDecrease, onIncrease, colors }) {
    const spokenName = name ?? label.toLowerCase();
    // Native accessibility ranges accept integers only. VoiceOver can read
    // the exact fractional value from text, while web sliders support decimals.
    const range = Platform.OS === 'web' || Number.isInteger(now) ? { min, max, now } : {};
    const isFirstValue = useRef(true);
    useEffect(() => {
        // Say the new value when it changes (not when the screen opens).
        if (isFirstValue.current) {
            isFirstValue.current = false;
            return;
        }
        AccessibilityInfo.announceForAccessibility?.(`${label}, ${spokenValue}`);
    }, [label, spokenValue]);
    return (<View style={styles.stepperRow}>
      <Text style={[styles.stepperLabel, { color: colors.textSecondary }]} importantForAccessibility="no" aria-hidden>{label}</Text>
      <View style={styles.stepperControls}>
        <Pressable
          onPress={onDecrease}
          accessibilityRole="button"
          accessibilityLabel={`Decrease ${spokenName}`}
          disabled={now <= min}
          style={({ pressed }) => [styles.stepperButton, { borderColor: colors.fieldBorder ?? colors.border, opacity: now <= min ? 0.45 : pressed ? 0.75 : 1 }]}
        >
          <Ionicons name="remove" size={20} color={colors.textPrimary} />
        </Pressable>
        <View
          accessible
          focusable
          accessibilityRole="adjustable"
          accessibilityLabel={label}
          accessibilityValue={{ ...range, text: spokenValue }}
          aria-valuemin={range.min}
          aria-valuemax={range.max}
          aria-valuenow={range.now}
          aria-valuetext={spokenValue}
          accessibilityActions={[{ name: 'increment' }, { name: 'decrement' }]}
          onAccessibilityAction={(event) => {
              if (event.nativeEvent.actionName === 'increment') onIncrease();
              if (event.nativeEvent.actionName === 'decrement') onDecrease();
          }}
          accessibilityLiveRegion="polite"
          onKeyDown={(event) => {
              // Web: arrow keys work like a slider.
              const key = event?.nativeEvent?.key ?? event?.key;
              if (key === 'ArrowUp' || key === 'ArrowRight') onIncrease();
              if (key === 'ArrowDown' || key === 'ArrowLeft') onDecrease();
          }}
          style={styles.stepperValueBox}
        >
          <Text style={[styles.stepperValue, { color: colors.textPrimary }]}>{value}</Text>
        </View>
        <Pressable
          onPress={onIncrease}
          accessibilityRole="button"
          accessibilityLabel={`Increase ${spokenName}`}
          disabled={now >= max}
          style={({ pressed }) => [styles.stepperButton, { borderColor: colors.fieldBorder ?? colors.border, opacity: now >= max ? 0.45 : pressed ? 0.75 : 1 }]}
        >
          <Ionicons name="add" size={20} color={colors.textPrimary} />
        </Pressable>
      </View>
    </View>);
}

export function WorkoutSetupScreen() {
    const router = useRouter();
    const {
        startWorkout,
        loadExercises,
        availableExercises,
        latestError,
        themeMode,
        authUser,
        profile,
        history,
        predictFatigue,
        loadFatigueHistory,
        workoutPreferences,
        saveWorkoutPreferences,
        loadEntitlements,
    } = useAppState();
    const { can, canUseExercise, planForExercise, planForFeature, earlyAccess, limits } = usePlan();
    const colors = getThemeColors(themeMode);
    const preferredDifficulty = workoutPreferences?.difficulty || 'beginner';
    const [selectedExercise, setSelectedExercise] = useState(null);
    const [showReadinessDetails, setShowReadinessDetails] = useState(false);
    const [difficulty, setDifficulty] = useState(preferredDifficulty);
    const [targetReps, setTargetReps] = useState(10);
    const [targetSets, setTargetSets] = useState(1);
    const [consentOpen, setConsentOpen] = useState(false);
    const [answers, setAnswers] = useState(null);
    const [check, setCheck] = useState(null);
    const report = answers && readinessAnswers(answers);
    const [externalLoadKg, setExternalLoadKg] = useState(0);
    const [isCheckingReadiness, setIsCheckingReadiness] = useState(false);
    const readinessRequestIdRef = useRef(0);

    const planParams = useLocalSearchParams();
    // Opened from "Start with <exercise>" on Today's plan: the coach's target
    // (already adjusted for today) wins over the readiness suggestion.
    const planTarget = useMemo(() => {
        if (!planParams?.exerciseId) {
            return null;
        }
        const reps = Number(planParams.targetReps);
        const sets = Number(planParams.targetSets);
        return {
            exerciseId: String(planParams.exerciseId),
            reps: Number.isFinite(reps) && reps > 0 ? Math.round(reps) : null,
            sets: Number.isFinite(sets) && sets > 0 ? Math.round(sets) : 1,
        };
        // Route params are read once, when the screen opens.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);
    const usesPlanTarget = Boolean(planTarget?.reps) && selectedExercise === planTarget?.exerciseId;
    // An exercise outside the user's own plan can still be open to them through
    // a program their coach assigned; the coach's plan then covers its load too,
    // as it does for any exercise started from the coach's plan for today.
    const isOwnExercise = useCallback(
        (exerciseId) => limits.exerciseIds == null || limits.exerciseIds.includes(exerciseId),
        [limits.exerciseIds],
    );
    const coachExerciseId = planParams?.assignmentId ? String(planParams.exerciseId ?? '') : null;
    const tracksLoad = useCallback(
        (exerciseId) => supportsExternalLoad(exerciseId)
            && (can('weighted_training') || !isOwnExercise(exerciseId) || exerciseId === coachExerciseId),
        [can, coachExerciseId, isOwnExercise],
    );
    const showsReadinessDetail = can('readiness_detail');
    const suggestsTarget = can('next_session_target');
    useEffect(() => {
        loadExercises();
        loadEntitlements();
        if (planTarget) {
            setSelectedExercise(planTarget.exerciseId);
            setTargetSets(planTarget.sets);
            if (planTarget.reps) {
                setTargetReps(planTarget.reps);
            }
        }
        const planLoad = Number(planParams?.externalLoadKg);
        if (Number.isFinite(planLoad) && planLoad > 0) {
            setExternalLoadKg(planLoad);
        }
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    useEffect(() => {
        setDifficulty(preferredDifficulty);
    }, [preferredDifficulty]);
    const chooseDifficulty = useCallback((nextDifficulty) => {
        setDifficulty(nextDifficulty);
        saveWorkoutPreferences({ difficulty: nextDifficulty });
    }, [saveWorkoutPreferences]);
    const resolvedExercises = useMemo(() => {
        if (!availableExercises?.length) {
            return exercises;
        }
        const preferredOrder = exercises.map((entry) => entry.id);
        return availableExercises
            .map((item) => {
                const local = exercises.find((entry) => entry.id === item.id);
                return {
                    id: item.id,
                    label: item.name,
                    image: local?.image ?? null,
                };
            })
            .sort((a, b) => {
                const aIndex = preferredOrder.indexOf(a.id);
                const bIndex = preferredOrder.indexOf(b.id);
                if (aIndex !== -1 && bIndex !== -1) {
                    return aIndex - bIndex;
                }
                if (aIndex !== -1) {
                    return -1;
                }
                if (bIndex !== -1) {
                    return 1;
                }
                return a.id.localeCompare(b.id);
            });
    }, [availableExercises]);
    const exerciseRows = useMemo(() => ([
        ...chunk(resolvedExercises, 2),
    ]), [resolvedExercises]);
    // Starting takes two server calls, which can take several seconds on a
    // slow connection. Ignore extra taps meanwhile so only one session starts.
    const startingRef = useRef(false);
    const [isStarting, setIsStarting] = useState(false);
    const begin = async (accept = false) => {
        if (!selectedExercise || startingRef.current || (accept && !consentOpen))
            return;
        startingRef.current = true;
        setIsStarting(true);
        try {
            if (accept) {
                await rememberLiveAnalysis(authUser?.id);
            } else if (!(await canUseLiveAnalysis(authUser?.id))) {
                setConsentOpen(true);
                return;
            }
            await startSelectedWorkout();
        }
        finally {
            startingRef.current = false;
            if (accept) setConsentOpen(false);
            setIsStarting(false);
        }
    };
    const startSelectedWorkout = async () => {
        const meta = getExerciseMetadata(selectedExercise);
        const loadKg = tracksLoad(selectedExercise) ? externalLoadKg : 0;
        const started = await startWorkout({
            exerciseName: selectedExercise,
            difficulty,
            targetSets,
            targetReps,
            assignmentId: planParams?.assignmentId ? String(planParams.assignmentId) : null,
            measurementType: meta.measurementType,
            metricLabel: meta.metricLabel,
            fatiguePrediction: activeFatiguePrediction,
            externalLoadKg: loadKg,
            readinessContext: check?.context ?? null,
        });
        if (started) {
            grantLiveConsent(started);
            resetCheck();
            router.push('/(app)/workout-live');
        }
    };
    const activeFatiguePrediction = check?.prediction ?? null;
    const lastExerciseSession = useMemo(
        () => findLatestSessionForExercise(history, selectedExercise),
        [history, selectedExercise],
    );
    const suggestedPlan = useMemo(
        () => {
            const plan = buildSuggestedRepTarget({
                prediction: activeFatiguePrediction,
                lastSession: lastExerciseSession,
                fallbackReps: targetReps,
                exerciseId: selectedExercise,
            });
            if (suggestsTarget) {
                return plan;
            }
            return { ...plan, label: 'Your target', detail: 'Set the target you want for this session.' };
        },
        [activeFatiguePrediction, lastExerciseSession, selectedExercise, suggestsTarget, targetReps],
    );
    const selectedMeta = getExerciseMetadata(selectedExercise);
    const featureSnapshot = activeFatiguePrediction?.featureSnapshot ?? {};
    const metricName = selectedMeta.measurementType === 'hold' ? 'seconds' : 'reps';
    const targetStep = selectedMeta.measurementType === 'hold' ? 5 : 1;
    const maxTarget = selectedMeta.measurementType === 'hold' ? 600 : 200;
    const resetCheck = () => {
        readinessRequestIdRef.current += 1;
        setIsCheckingReadiness(false);
        setShowReadinessDetails(false);
        setAnswers(null);
        if (check) setTargetReps(check.previousTarget);
        setCheck(null);
    };
    const refreshReadiness = async () => {
        if (!report || isCheckingReadiness || !selectedExercise) return;
        const exerciseId = selectedExercise;
        const requestId = ++readinessRequestIdRef.current;
        const loadKg = tracksLoad(exerciseId) ? externalLoadKg : 0;
        setIsCheckingReadiness(true);
        const context = { ...report, externalLoadKg: loadKg, bodyWeightKg: profile?.weightKg };
        const prediction = await predictFatigue({ exerciseId, userContext: context, recentWindowDays: 14 });
        if (requestId !== readinessRequestIdRef.current) {
            return;
        }
        if (showsReadinessDetail) {
            await loadFatigueHistory(exerciseId);
        }
        if (requestId !== readinessRequestIdRef.current) {
            return;
        }
        // The coach's plan target stays; the check still explains how you feel.
        const keepPlanTarget = Boolean(planTarget?.reps) && exerciseId === planTarget?.exerciseId;
        if (prediction && suggestsTarget && !keepPlanTarget) {
            const lastSession = findLatestSessionForExercise(history, exerciseId);
            const plan = buildSuggestedRepTarget({
                prediction,
                lastSession,
                fallbackReps: targetReps,
                exerciseId,
            });
            setTargetReps(plan.targetReps);
        }
        if (prediction) setCheck({ prediction, context, previousTarget: targetReps });
        setIsCheckingReadiness(false);
    };

    const selectExercise = (exerciseId) => {
        if (!canUseExercise(exerciseId)) {
            router.push('/(app)/plans');
            return;
        }
        if (!tracksLoad(exerciseId)) {
            setExternalLoadKg(0);
        }
        const meta = getExerciseMetadata(exerciseId);
        resetCheck();
        const defaultTarget = meta.measurementType === 'hold' ? 30 : 10;
        const isPlanExercise = Boolean(planTarget?.reps) && exerciseId === planTarget?.exerciseId;
        setTargetReps(isPlanExercise ? planTarget.reps : defaultTarget);
        setTargetSets(isPlanExercise ? planTarget.sets : 1);
        setSelectedExercise(exerciseId);
    };
    // Back from "Choose intensity" goes to the exercise grid, unless the
    // screen was opened straight from Today's plan: then it goes back there.
    const backToGrid = planTarget ? undefined : () => setSelectedExercise(null);
    useEffect(() => {
        if (!selectedExercise || planTarget) {
            return undefined;
        }
        const sub = BackHandler.addEventListener('hardwareBackPress', () => {
            setSelectedExercise(null);
            return true;
        });
        return () => sub.remove();
    }, [selectedExercise, planTarget]);
    const exerciseLabel = resolvedExercises.find((e) => e.id === selectedExercise)?.label ?? '';
    const selectedSupportsLoad = tracksLoad(selectedExercise);
    const loadIsLocked = supportsExternalLoad(selectedExercise) && !selectedSupportsLoad;
    const readinessLocked = !showsReadinessDetail || activeFatiguePrediction?.detailLocked === true;
    return (<SafeAreaView role="main" style={[styles.safe, { backgroundColor: colors.background }]}>
      {!selectedExercise ? (<ScrollView contentContainerStyle={[styles.exerciseRoot, { paddingHorizontal: H_PADDING, paddingBottom: H_PADDING }]} showsVerticalScrollIndicator={false}>
          <ScreenHeader
            showBack
            icon="barbell-outline"
            title="Workout setup"
            subtitle="Choose an exercise to tune your target."
          />

          <View style={[styles.gridOuter, { gap: GRID_GAP, marginTop: 12 }]}>
            {exerciseRows.map((row, rowIndex) => (<View key={rowIndex} style={[styles.gridRow, { gap: GRID_GAP }]}>
                {row.map((item) => {
                    const isLocked = !canUseExercise(item.id);
                    const paidPlan = planForExercise(item.id);
                    const planNote = !paidPlan || isLocked
                        ? null
                        : earlyAccess
                            ? 'Free in early access'
                            : !isOwnExercise(item.id)
                                ? 'From your coach'
                                : null;
                    return (<Pressable key={item.id} style={({ pressed }) => [
                        styles.exerciseCard,
                        {
                            backgroundColor: colors.surface,
                            borderColor: colors.border,
                            opacity: pressed ? 0.9 : 1,
                        },
                    ]} onPress={() => selectExercise(item.id)} accessibilityRole="button" accessibilityLabel={isLocked ? `${item.label}, locked` : item.label} accessibilityHint={isLocked ? 'Opens the plans page' : 'Choose this exercise'}>
                    <View style={[styles.cardImageWrap, { backgroundColor: item.image ? colors.surfaceAlt : `${colors.brandAlt}14` }]}>
                      {item.image ? (
                        <Image source={item.image} style={[styles.cardImage, isLocked && styles.cardImageLocked]} contentFit="cover" alt={item.label} />
                      ) : (
                        <View style={[styles.cardIllustration, isLocked && styles.cardImageLocked]} importantForAccessibility="no-hide-descendants" aria-hidden>
                          <MaterialCommunityIcons name="dumbbell" size={72} color={colors.brandAlt} />
                        </View>
                      )}
                    </View>
                    <Text style={[styles.cardLabel, { color: colors.textPrimary }]} numberOfLines={2}>
                      {item.label}
                    </Text>
                    <PlanTag plan={paidPlan} locked={isLocked} style={styles.exercisePlanTag} />
                    {planNote ? (
                      <Text style={[styles.cardNote, { color: colors.textSecondary }]} numberOfLines={1}>
                        {planNote}
                      </Text>
                    ) : null}
                  </Pressable>);
                })}
              </View>))}
          </View>
          {latestError ? <Text style={[styles.error, { color: colors.danger }]}>{latestError}</Text> : null}
        </ScrollView>) : (<>
        <ScrollView automaticallyAdjustKeyboardInsets style={styles.fill} contentContainerStyle={styles.scrollContent} showsVerticalScrollIndicator={false} keyboardShouldPersistTaps="handled">
          <ScreenHeader
            showBack
            onBackPress={backToGrid}
            icon="pulse-outline"
            title="Choose intensity"
            subtitle={exerciseLabel}
          />

          <View style={[styles.cameraTip, { backgroundColor: colors.surfaceAlt }]}>
            <Ionicons name="phone-portrait-outline" size={20} color={colors.brandAlt} />
            <Text style={[styles.cameraTipText, { color: colors.textPrimary }]}>{selectedMeta.cameraTip}</Text>
          </View>

          <View style={[styles.readinessCard, { backgroundColor: colors.surface, borderColor: colors.border }]}>
            <View style={styles.readinessHeader}>
              <View style={styles.readinessCopy}>
                <Text style={[styles.panelTitle, { color: colors.textPrimary }]}>Optional readiness check</Text>
                <Text style={[styles.panelHint, { color: colors.textSecondary }]}>
                  {isCheckingReadiness
                    ? 'Checking your answers…'
                    : activeFatiguePrediction
                        ? fatigueHeadline(activeFatiguePrediction.fatigueLevel)
                        : 'Skip this and choose your own target, or add a check-in.'}
                </Text>
              </View>
              <View style={[styles.scorePill, { borderColor: colors.border, backgroundColor: colors.surfaceAlt }]}>
                {readinessLocked ? (
                  <Ionicons name="lock-closed" size={18} color={colors.warning} accessibilityLabel="Locked" />
                ) : (
                  <Text style={[styles.scoreValue, { color: colors.brandAlt }]}>
                    {activeFatiguePrediction?.readinessScore ?? '--'}
                  </Text>
                )}
                <Text style={[styles.scoreLabel, { color: colors.textSecondary }]}>estimate /100</Text>
              </View>
            </View>

            <View style={styles.readinessInputs}>
              <Text style={[styles.panelHint, { color: colors.textSecondary }]}>
                AI feedback and readiness estimates can be wrong. For fitness only. CoachVision does not provide medical advice, diagnose conditions or prevent injuries. Stop if you feel pain or dizziness.
              </Text>
              {!answers ? (
                <PrimaryButton variant="secondary" title="Add readiness check" onPress={() => setAnswers({ sleep: '', soreness: '', stress: '' })} />
              ) : (
                <>
                  {!check ? (
                    <>
                      <Text style={[styles.panelHint, { color: colors.textSecondary }]}>
                        Checking sends and saves your answers, workout load and available profile weight on CoachVision servers for readiness estimates before and after training. Rate from 1 (low) to 5 (high).
                      </Text>
                      {[['sleep', 'Sleep hours (0–16)'], ['soreness', 'Soreness (1–5)'], ['stress', 'Stress (1–5)']].map(([key, label]) => (
                        <View key={key} style={styles.stepperRow}>
                          <Text style={[styles.stepperLabel, { color: colors.textSecondary }]}>{label}</Text>
                          <TextInput
                            accessibilityLabel={label}
                            keyboardType={key === 'sleep' ? 'decimal-pad' : 'number-pad'}
                            editable={!isCheckingReadiness}
                            style={{ color: colors.textPrimary, borderColor: colors.border, borderWidth: 1, borderRadius: 10, padding: 12, minWidth: 76 }}
                            value={answers[key]}
                            onChangeText={(value) => setAnswers((prev) => ({ ...prev, [key]: toPlainDigits(value) }))}
                          />
                        </View>
                      ))}
                      <PrimaryButton title="Save and check readiness" disabled={!report} busy={isCheckingReadiness} onPress={refreshReadiness} />
                    </>
                  ) : null}
                  <PrimaryButton variant="ghost" title={check || isCheckingReadiness ? 'Continue without using this check' : 'Skip readiness'} onPress={resetCheck} />
                </>
              )}
              {selectedSupportsLoad ? (
                <ReadinessStepper
                  label="Load"
                  name="load"
                  value={`${externalLoadKg} kg`}
                  spokenValue={`${externalLoadKg} kilograms`}
                  now={externalLoadKg}
                  min={0}
                  max={300}
                  onDecrease={() => { if (check || isCheckingReadiness) resetCheck(); setExternalLoadKg((prev) => clamp(prev - 2, 0, 300)); }}
                  onIncrease={() => { if (check || isCheckingReadiness) resetCheck(); setExternalLoadKg((prev) => clamp(prev + 2, 0, 300)); }}
                  colors={colors}
                />
              ) : null}
            </View>

            {loadIsLocked ? (
              <LockedNotice
                plan={planForFeature('weighted_training')}
                message="Log the weight you lift so your daily check-in counts it."
              />
            ) : null}

            {readinessLocked ? (
              <LockedNotice
                plan={planForFeature('readiness_detail')}
                message="See how ready you are out of 100, why, and a suggested target."
              />
            ) : activeFatiguePrediction ? (
              <>
                <Text style={[styles.recommendationText, { color: colors.textSecondary }]}>
                  {activeFatiguePrediction.recommendation}
                </Text>
                <Pressable
                  onPress={() => setShowReadinessDetails((open) => !open)}
                  accessibilityRole="button"
                  accessibilityState={{ expanded: showReadinessDetails }}
                  aria-expanded={showReadinessDetails}
                  style={styles.detailsToggle}
                >
                  <Text style={[styles.detailsToggleText, { color: colors.brandAlt }]}>
                    {showReadinessDetails ? 'Hide details' : 'Why this suggestion?'}
                  </Text>
                  <Ionicons name={showReadinessDetails ? 'chevron-up' : 'chevron-down'} size={16} color={colors.brandAlt} />
                </Pressable>
                {showReadinessDetails ? (
                <View style={styles.loadRow}>
                  <View style={[styles.loadBox, { backgroundColor: colors.surfaceAlt }]}>
                    <Text style={[styles.loadValue, { color: colors.textPrimary }]}>
                      {featureSnapshot.reps_7d ?? 0}
                    </Text>
                    <Text style={[styles.loadLabel, { color: colors.textSecondary }]}>recent {metricName}</Text>
                  </View>
                  <View style={[styles.loadBox, { backgroundColor: colors.surfaceAlt }]}>
                    <Text style={[styles.loadValue, { color: colors.textPrimary }]}>
                      {featureSnapshot.sessions_7d ?? 0}
                    </Text>
                    <Text style={[styles.loadLabel, { color: colors.textSecondary }]}>recent sessions</Text>
                  </View>
                  <View style={[styles.loadBox, { backgroundColor: colors.surfaceAlt }]}>
                    <Text style={[styles.loadValue, { color: colors.textPrimary }]}>
                      {lastExerciseSession?.reps ?? 0}
                    </Text>
                    <Text style={[styles.loadLabel, { color: colors.textSecondary }]}>last {metricName}</Text>
                  </View>
                  {selectedSupportsLoad ? (
                    <View style={[styles.loadBox, { backgroundColor: colors.surfaceAlt }]}>
                      <Text style={[styles.loadValue, { color: colors.textPrimary }]}>
                        {externalLoadKg}
                      </Text>
                      <Text style={[styles.loadLabel, { color: colors.textSecondary }]}>load kg</Text>
                    </View>
                  ) : null}
                </View>
                ) : null}
              </>
            ) : null}

            <View style={[styles.targetPanel, { backgroundColor: colors.surfaceAlt }]}>
              <View style={styles.targetCopy}>
                <Text style={[styles.targetTitle, { color: colors.textPrimary }]} accessibilityRole="header">
                  {usesPlanTarget ? "Your coach's target" : suggestedPlan.label}
                </Text>
                <Text style={[styles.targetHint, { color: colors.textSecondary }]}>
                  {usesPlanTarget
                      ? `From today's plan: ${targetSets} ${targetSets === 1 ? 'set' : 'sets'} of ${planTarget.reps} ${suggestedPlan.unit}. You can still change it.`
                      : suggestedPlan.detail}
                </Text>
              </View>
              {usesPlanTarget ? (
                <ReadinessStepper
                  label="Sets"
                  value={`${targetSets} ${targetSets === 1 ? 'set' : 'sets'}`}
                  spokenValue={`${targetSets} ${targetSets === 1 ? 'set' : 'sets'}`}
                  now={targetSets}
                  min={1}
                  max={20}
                  onDecrease={() => setTargetSets((prev) => clamp(prev - 1, 1, 20))}
                  onIncrease={() => setTargetSets((prev) => clamp(prev + 1, 1, 20))}
                  colors={colors}
                />
              ) : null}
              <ReadinessStepper
                label={selectedMeta.targetLabel}
                name="target"
                value={`${targetReps} ${suggestedPlan.unit}`}
                spokenValue={`${targetReps} ${suggestedPlan.unit}`}
                now={targetReps}
                min={targetStep}
                max={maxTarget}
                onDecrease={() => setTargetReps((prev) => clamp(prev - targetStep, targetStep, maxTarget))}
                onIncrease={() => setTargetReps((prev) => clamp(prev + targetStep, targetStep, maxTarget))}
                colors={colors}
              />
            </View>

          </View>

          <Text style={[styles.panelTitle, { color: colors.textPrimary }]} nativeID="intensity-label" accessibilityRole="header">Intensity</Text>
          <View style={styles.intensityList} accessibilityRole="radiogroup" aria-labelledby="intensity-label">
            {difficulties.map((item) => {
                const isActive = difficulty === item.id;
                return (<Pressable
                    key={item.id}
                    onPress={() => chooseDifficulty(item.id)}
                    accessibilityRole="radio"
                    accessibilityState={{ checked: isActive }}
                    aria-checked={isActive}
                    accessibilityLabel={`${item.label}. ${item.hint}`}
                    style={[
                        styles.intensityCard,
                        {
                            backgroundColor: isActive ? colors.surfaceAlt : colors.surface,
                            borderColor: isActive ? colors.brandAlt : colors.border,
                            borderWidth: isActive ? 2 : 1,
                        },
                    ]}>
                  <View style={styles.intensityHeader}>
                    <View style={[styles.intensityIcon, { backgroundColor: colors.surfaceAlt }]}>
                      <Ionicons name={item.icon} size={19} color={isActive ? colors.brandAlt : colors.textSecondary} />
                    </View>
                    <View style={styles.intensityCopy}>
                      <Text style={[
                            styles.intensityTitle,
                            { color: isActive ? colors.brandAlt : colors.textPrimary },
                        ]}>
                        {item.label}
                      </Text>
                      <Text style={[styles.intensityHint, { color: colors.textSecondary }]}>
                        {item.hint}
                      </Text>
                    </View>
                    {isActive ? <Ionicons name="checkmark-circle" size={20} color={colors.brandAlt} /> : null}
                  </View>
                </Pressable>);
            })}
          </View>

        </ScrollView>
        {/* Start stays in reach while the person adjusts the check above. */}
        <View style={[styles.startBar, { backgroundColor: colors.background, borderTopColor: colors.border }]}>
          {latestError ? <Text style={[styles.error, { color: colors.danger }]}>{latestError}</Text> : null}
          <PrimaryButton icon="videocam-outline" title={check ? 'Continue to live workout' : 'Continue without readiness'} busy={isStarting} onPress={() => { if (!check) resetCheck(); return begin(); }} />
          <Modal visible={consentOpen} animationType="slide" onRequestClose={() => { if (!isStarting) setConsentOpen(false); }}>
            <SafeAreaView style={[styles.safe, { backgroundColor: colors.background }]}>
              <ScrollView contentContainerStyle={{ padding: 24, gap: 20 }}>
                <Text accessibilityRole="header" style={[styles.panelTitle, { color: colors.textPrimary }]}>Allow live workout analysis?</Text>
                <Text style={[styles.panelHint, { color: colors.textPrimary }]}>
                  During live workouts, CoachVision uses your camera to estimate body positions on your device. Video stays on your device. When you start tracking, body landmark coordinates, timing and workout details go to CoachVision servers for rep counting and form feedback. Workout results, including reps and joint angles, are saved to your account. Linked coaches and administrators can observe live metrics. Administrators may also see numeric pose data.
                </Text>
                <Text style={[styles.panelHint, { color: colors.textPrimary }]}>
                  This is fitness guidance only, not medical advice. AI may make mistakes. Your choice applies to future live workouts on this device. Withdraw it in Settings or tap Stop camera during a workout. Previously sent data may remain.
                </Text>
                {latestError ? <Text style={{ color: colors.danger }}>{latestError}</Text> : null}
                <PrimaryButton variant="ghost" title="Privacy policy" onPress={() => openLegalPage(LEGAL_PAGES.privacy)} />
                <PrimaryButton title="I agree and allow camera" busy={isStarting} onPress={() => begin(true)} />
                <PrimaryButton variant="secondary" title="Decline and go back" disabled={isStarting} onPress={() => setConsentOpen(false)} />
              </ScrollView>
            </SafeAreaView>
          </Modal>
        </View>
        </>)}
      <AiPrefetch />
    </SafeAreaView>);
}
const styles = StyleSheet.create({
    safe: { flex: 1 },
    fill: { flex: 1 },
    startBar: { paddingHorizontal: 20, paddingTop: 12, paddingBottom: 16, borderTopWidth: 1, gap: 8 },
    detailsToggle: { flexDirection: 'row', alignItems: 'center', gap: 4, alignSelf: 'flex-start', minHeight: 44 },
    detailsToggleText: { fontSize: 14, fontWeight: '800' },
    exerciseRoot: { flexGrow: 1 },
    scrollContent: { padding: 20, paddingBottom: 32, gap: 16 },
    gridOuter: {},
    gridRow: {
        flexDirection: 'row',
    },
    exerciseCard: {
        flex: 1,
        minWidth: 0,
        minHeight: 172,
        borderRadius: 8,
        borderWidth: 1,
        padding: 10,
        overflow: 'hidden',
        justifyContent: 'space-between',
    },
    cardImageWrap: {
        width: '100%',
        aspectRatio: 1.18,
        borderRadius: 8,
        overflow: 'hidden',
    },
    cardImage: {
        width: '100%',
        height: '100%',
    },
    cardIllustration: {
        flex: 1,
        alignItems: 'center',
        justifyContent: 'center',
    },
    cardLabel: {
        fontSize: 16,
        fontWeight: '700',
        textAlign: 'center',
        marginTop: 8,
    },
    cardImageLocked: {
        opacity: 0.35,
    },
    exercisePlanTag: {
        alignSelf: 'center',
        marginTop: 4,
    },
    cardNote: {
        fontSize: 11,
        fontWeight: '600',
        textAlign: 'center',
        marginTop: 2,
    },
    cameraTip: { flexDirection: 'row', alignItems: 'center', gap: 10, borderRadius: 8, padding: 12 },
    cameraTipText: { flex: 1, fontSize: 14, fontWeight: '600', lineHeight: 20 },
    readinessCard: {
        borderRadius: 8,
        borderWidth: 1,
        padding: 14,
        gap: 12,
    },
    readinessHeader: {
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'space-between',
        gap: 12,
    },
    // The text wraps so the score never gets pushed off the card.
    readinessCopy: { flex: 1, minWidth: 0 },
    panelTitle: { fontSize: 17, fontWeight: '800' },
    panelHint: { fontSize: 13, marginTop: 2 },
    scorePill: {
        flexShrink: 0,
        minWidth: 76,
        paddingHorizontal: 6,
        minHeight: 58,
        borderRadius: 8,
        borderWidth: 1,
        alignItems: 'center',
        justifyContent: 'center',
    },
    scoreValue: { fontSize: 22, fontWeight: '900' },
    scoreLabel: { fontSize: 11, fontWeight: '700', textTransform: 'uppercase' },
    readinessInputs: { gap: 8 },
    stepperRow: {
        minHeight: 34,
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'space-between',
        gap: 10,
    },
    stepperLabel: { fontSize: 13, fontWeight: '700' },
    stepperControls: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 8,
    },
    stepperValueBox: { minWidth: 72, minHeight: 44, alignItems: 'center', justifyContent: 'center', borderRadius: 8 },
    stepperButton: {
        width: 44,
        height: 44,
        borderRadius: 8,
        borderWidth: 1,
        alignItems: 'center',
        justifyContent: 'center',
    },
    stepperValue: {
        textAlign: 'center',
        fontSize: 14,
        fontWeight: '800',
    },
    recommendationText: { lineHeight: 19 },
    loadRow: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
    loadBox: {
        flexBasis: '47%',
        flexGrow: 1,
        minHeight: 58,
        borderRadius: 8,
        alignItems: 'center',
        justifyContent: 'center',
        paddingHorizontal: 6,
    },
    loadValue: { fontSize: 17, fontWeight: '900' },
    loadLabel: { fontSize: 10, fontWeight: '700', textAlign: 'center', marginTop: 2 },
    targetPanel: {
        borderRadius: 10,
        padding: 12,
        gap: 8,
    },
    targetCopy: { gap: 2 },
    targetTitle: { fontSize: 15, fontWeight: '800' },
    targetHint: { fontSize: 12, lineHeight: 17 },
    intensityList: { gap: 10 },
    intensityCard: {
        borderRadius: 8,
        padding: 16,
        gap: 4,
    },
    intensityHeader: { flexDirection: 'row', alignItems: 'center', gap: 12 },
    intensityIcon: {
        width: 38,
        height: 38,
        borderRadius: 8,
        alignItems: 'center',
        justifyContent: 'center',
    },
    intensityCopy: { flex: 1, minWidth: 0 },
    intensityTitle: { fontSize: 17, fontWeight: '700' },
    intensityHint: { fontSize: 13 },
    error: { fontSize: 13, marginTop: 6 },
});
