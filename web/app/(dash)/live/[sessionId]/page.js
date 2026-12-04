'use client';

import Link from 'next/link';
import { useParams, useSearchParams } from 'next/navigation';
import { useEffect, useRef, useState } from 'react';
import { PlanNotice } from '@/components/PlanNotice';
import { buildWsUrl } from '@/lib/api';
import { useAuth } from '@/lib/auth-context';
import { planForFeature } from '@/lib/plans';
import { ErrorBox } from '@/components/ErrorBox';

const FORM_TONES = {
  Correct: 'var(--success)',
};

function formatClock(totalSeconds) {
  const mins = Math.floor(totalSeconds / 60);
  const secs = totalSeconds % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

export default function LiveSessionPage() {
  const { sessionId } = useParams();
  const searchParams = useSearchParams();
  const { entitlements } = useAuth();
  const clientName = searchParams.get('client') || 'Client';
  const exerciseHint = searchParams.get('exercise') || '';

  const [status, setStatus] = useState('connecting'); // connecting | live | ended | error | locked
  const [errorText, setErrorText] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [elapsed, setElapsed] = useState(0);
  const startedRef = useRef(Date.now());
  const socketRef = useRef(null);

  useEffect(() => {
    if (!sessionId) return undefined;

    const socket = new WebSocket(buildWsUrl(`/ws/observe/${sessionId}`));
    socketRef.current = socket;

    socket.onmessage = (event) => {
      let message;
      try {
        message = JSON.parse(event.data);
      } catch {
        return;
      }
      if (message.type === 'observing') {
        setStatus('live');
        if (typeof message.startedAt === 'number') {
          startedRef.current = message.startedAt * 1000;
        }
      } else if (message.type === 'metrics') {
        setMetrics(message);
      } else if (message.type === 'ended') {
        setStatus('ended');
        socket.close();
      } else if (message.type === 'error') {
        // PLAN_REQUIRED: the trainer's plan does not include live monitoring.
        setStatus(message.code === 'PLAN_REQUIRED' ? 'locked' : 'error');
        setErrorText(message.message || 'Connection rejected.');
        socket.close();
      }
    };
    socket.onerror = () => {
      setStatus((prev) => (['live', 'ended', 'locked'].includes(prev) ? prev : 'error'));
      setErrorText((prev) => prev || 'Could not connect to the live session.');
    };
    socket.onclose = () => {
      setStatus((prev) => (['ended', 'error', 'locked'].includes(prev) ? prev : 'ended'));
    };

    const keepAlive = setInterval(() => {
      if (socket.readyState === WebSocket.OPEN) {
        socket.send('ping');
      }
    }, 25000);

    return () => {
      clearInterval(keepAlive);
      socket.close();
    };
  }, [sessionId]);

  useEffect(() => {
    if (status !== 'live') return undefined;
    const tick = setInterval(() => {
      setElapsed(Math.max(0, Math.floor((Date.now() - startedRef.current) / 1000)));
    }, 1000);
    return () => clearInterval(tick);
  }, [status]);

  const measurementLabel = metrics?.measurementLabel === 'SEC' ? 'seconds' : 'reps';
  const formName = metrics?.formName || '—';
  const formColor = FORM_TONES[formName] || (metrics?.formName ? 'var(--warning)' : 'var(--text-dim)');
  // voice arrives as {label, text} from the backend; tolerate a plain string too.
  const voiceText = typeof metrics?.voice === 'string' ? metrics.voice : metrics?.voice?.text || null;
  const feedbackText =
    typeof metrics?.feedback === 'string' ? metrics.feedback : metrics?.feedback?.text || null;

  return (
    <>
      <div className="row between">
        <div>
          <h1 className="page-title" style={{ textTransform: 'capitalize' }}>
            {clientName} — live workout
          </h1>
          <p className="page-subtitle" style={{ textTransform: 'capitalize' }}>
            {(metrics?.sessionId ? exerciseHint : exerciseHint).replace(/_/g, ' ') || 'Live session'}
          </p>
        </div>
        <span
          className={`badge ${status === 'live' ? 'danger' : status === 'ended' ? 'dim' : 'warning'}`}
          style={{ height: 'fit-content' }}
        >
          {status === 'live' ? '● LIVE' : status === 'ended' ? 'ended' : status}
        </span>
      </div>

      {status === 'error' ? (
        <>
          <ErrorBox>{errorText}</ErrorBox>
          <p style={{ marginBottom: 14 }}>
            <Link href="/clients" style={{ color: 'var(--brand)', fontWeight: 800, textDecoration: 'underline' }}>
              Back to clients
            </Link>
          </p>
        </>
      ) : null}

      {status === 'locked' ? (
        <PlanNotice plan={planForFeature(entitlements, 'live_monitoring')}>
          Watch your clients&apos; workouts live, rep by rep. Their finished sessions still appear on the client page.
        </PlanNotice>
      ) : null}

      {status === 'ended' ? (
        <div className="card" style={{ marginBottom: 14 }}>
          <p>
            The workout has ended.{' '}
            <Link href="/clients" style={{ color: 'var(--brand)', fontWeight: 800, textDecoration: 'underline' }}>
              Back to clients
            </Link>{' '}
            <span className="muted">The full session breakdown will appear on the client page.</span>
          </p>
        </div>
      ) : null}

      <div className="grid cols-2" style={{ marginBottom: 14 }}>
        <div className="card" style={{ textAlign: 'center', padding: '34px 18px' }}>
          <div style={{ fontSize: 84, fontWeight: 900, lineHeight: 1, color: 'var(--brand)' }}>
            {metrics?.count ?? 0}
          </div>
          <div className="muted" style={{ marginTop: 8, fontWeight: 800, textTransform: 'uppercase', fontSize: 12 }}>
            {measurementLabel}
          </div>
        </div>
        <div className="card" style={{ textAlign: 'center', padding: '34px 18px' }}>
          <div style={{ fontSize: 84, fontWeight: 900, lineHeight: 1 }}>{formatClock(elapsed)}</div>
          <div className="muted" style={{ marginTop: 8, fontWeight: 800, textTransform: 'uppercase', fontSize: 12 }}>
            elapsed
          </div>
        </div>
      </div>

      <div className="grid cols-2" style={{ marginBottom: 14 }}>
        <div className="stat-card">
          <div className="value" style={{ color: formColor }}>{formName}</div>
          <div className="label">
            Form
            {metrics?.formConfidence != null ? ` · ${Math.round(metrics.formConfidence * 100)}% confidence` : ''}
            {metrics?.formSource ? ` · ${metrics.formSource === 'xgboost' ? 'AI model' : 'rules'}` : ''}
          </div>
        </div>
        <div className="stat-card">
          <div className="value" style={{ textTransform: 'capitalize' }}>{metrics?.state || '—'}</div>
          <div className="label">Movement phase</div>
        </div>
      </div>

      <div className="card">
        <div className="section-title">Live coaching feedback</div>
        <p style={{ fontSize: 18, lineHeight: 1.6, fontWeight: 700 }}>
          {feedbackText || (status === 'live' ? 'Waiting for movement…' : 'Waiting for connection…')}
        </p>
        {voiceText ? (
          <p className="muted" style={{ marginTop: 6 }}>
            Voice cue sent to client: &ldquo;{voiceText}&rdquo;
          </p>
        ) : null}
      </div>
    </>
  );
}
