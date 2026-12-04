'use client';

import Link from 'next/link';
import { useParams } from 'next/navigation';
import { useEffect, useMemo, useState } from 'react';
import { api } from '@/lib/api';
import { useAuth } from '@/lib/auth-context';
import { Sparkline } from '@/components/Sparkline';
import { ErrorBox } from '@/components/ErrorBox';
import { PlanNotice } from '@/components/PlanNotice';
import { exerciseLabel, isHold } from '@/lib/exercises';
import { formatDate, formatDateTime, formatDuration, plural } from '@/lib/format';
import { isPlanRequired, planForFeature, planForHigherLimit } from '@/lib/plans';

const isScored = (score) => Number(score) > 0;

/** "40 reps" for rep exercises, "2m 25s held" for plank and wall sit. */
function formatOutput(session) {
  const amount = session.totalReps ?? 0;
  return isHold(session.exerciseId) ? `${formatDuration(amount)} held` : plural(amount, 'rep');
}

function scoreTone(score) {
  return score >= 80 ? 'success' : score >= 60 ? 'warning' : 'danger';
}

export default function ClientDetailPage() {
  const { clientId } = useParams();
  const { entitlements } = useAuth();
  const historyDays = entitlements.limits.historyDays;
  const fullDetailPlan = planForFeature(entitlements, 'full_client_session_detail');

  // The name comes from the coach's own client list, so a direct link or a reload still shows it.
  const [client, setClient] = useState(undefined); // undefined: loading, null: not one of your clients
  const [sessions, setSessions] = useState([]);
  // Totals from the server: the list only holds sessions inside the history
  // window of the trainer's plan.
  const [serverTotals, setServerTotals] = useState(null);
  const [assignments, setAssignments] = useState([]);
  const [detail, setDetail] = useState(null);
  const [detailFor, setDetailFor] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!clientId) return;
    let cancelled = false;
    api('/trainer/clients')
      .then((rows) => {
        if (cancelled) return;
        const found = rows.find((row) => String(row.clientId) === String(clientId)) || null;
        setClient(found);
        if (!found) return;
        api(`/trainer/clients/${clientId}/sessions`)
          .then((rows2) => !cancelled && setSessions(rows2))
          .catch((err) => !cancelled && setError(err?.message || "Couldn't load this client's workouts."));
        api(`/trainer/clients/${clientId}/sessions/stats`)
          .then((totals) => !cancelled && setServerTotals(totals))
          .catch(() => !cancelled && setServerTotals(null));
        api(`/trainer/clients/${clientId}/assignments`)
          .then((rows2) => !cancelled && setAssignments(rows2))
          .catch(() => !cancelled && setAssignments([]));
      })
      .catch((err) => {
        if (cancelled) return;
        setClient(null);
        setError(err?.message || "Couldn't load this client.");
      });
    return () => {
      cancelled = true;
    };
  }, [clientId]);

  useEffect(() => {
    if (client === undefined) return;
    document.title = client ? `${client.displayName} | CoachVision Dashboard` : 'Client | CoachVision Dashboard';
  }, [client]);

  const activeAssignment = assignments.find((a) => a.status === 'active') || null;

  // Chronological series for the charts (API returns newest first).
  const chartData = useMemo(() => {
    const chrono = [...sessions].reverse();
    return {
      scores: chrono.filter((s) => isScored(s.avgFormScore)).map((s) => Number(s.avgFormScore)),
      reps: chrono.filter((s) => !isHold(s.exerciseId)).map((s) => s.totalReps ?? 0),
      holds: chrono.filter((s) => isHold(s.exerciseId)).map((s) => s.totalReps ?? 0),
    };
  }, [sessions]);

  const openDetail = async (session) => {
    if (detailFor === session.id) {
      setDetailFor(null);
      setDetail(null);
      return;
    }
    setDetailFor(session.id);
    setDetail(null);
    try {
      setDetail(await api(`/trainer/clients/${clientId}/sessions/${session.id}`));
    } catch (err) {
      setDetail({
        error: err?.message || "Couldn't load this workout's breakdown.",
        planRequired: isPlanRequired(err),
      });
    }
  };

  const totalReps = sessions
    .filter((s) => !isHold(s.exerciseId))
    .reduce((sum, s) => sum + (s.totalReps ?? 0), 0);
  const holdSeconds = sessions
    .filter((s) => isHold(s.exerciseId))
    .reduce((sum, s) => sum + (s.totalReps ?? 0), 0);
  // Reps, hold time and form score come from the listed workouts, so say which window they cover.
  const windowNote = historyDays != null ? ` · last ${historyDays} days` : '';
  const hiddenCount = serverTotals ? Math.max(0, serverTotals.totalCompleted - serverTotals.visibleCompleted) : 0;
  const avgScore = chartData.scores.length
    ? Math.round(chartData.scores.reduce((a, b) => a + b, 0) / chartData.scores.length)
    : null;

  const breadcrumb = (
    <nav aria-label="Breadcrumb" style={{ marginBottom: 8 }}>
      <Link href="/clients" className="breadcrumb">
        ‹ Clients
      </Link>
    </nav>
  );

  if (client === undefined) {
    return (
      <>
        {breadcrumb}
        <p className="muted">Loading…</p>
      </>
    );
  }

  if (client === null) {
    return (
      <>
        {breadcrumb}
        <h1 className="page-title">Client</h1>
        {error ? (
          <ErrorBox>{error}</ErrorBox>
        ) : (
          <p className="page-subtitle">This person is not one of your clients any more.</p>
        )}
      </>
    );
  }

  return (
    <>
      {breadcrumb}
      <h1 className="page-title" style={{ textTransform: 'capitalize' }}>
        {client.displayName}
      </h1>
      <p className="page-subtitle">Workout history, form scores and plan progress.</p>
      {error ? <ErrorBox>{error}</ErrorBox> : null}
      {historyDays != null ? (
        <PlanNotice plan={planForHigherLimit(entitlements, 'historyDays')} title={`Showing the last ${historyDays} days`}>
          {hiddenCount > 0
            ? `${plural(hiddenCount, 'older workout')} ${hiddenCount === 1 ? 'is' : 'are'} kept and appear${hiddenCount === 1 ? 's' : ''} when you upgrade.`
            : 'Older workouts are kept and appear when you upgrade.'}
        </PlanNotice>
      ) : null}

      <div className="grid stats" style={{ marginBottom: 14 }}>
        <div className="stat-card">
          <div className="value">{serverTotals?.totalCompleted ?? sessions.length}</div>
          <div className="label">Completed workouts</div>
        </div>
        <div className="stat-card">
          <div className="value">{totalReps}</div>
          <div className="label">Total reps{windowNote}</div>
        </div>
        <div className="stat-card">
          <div className="value">{formatDuration(holdSeconds)}</div>
          <div className="label">Hold time{windowNote}</div>
        </div>
        <div className="stat-card">
          <div className="value">{avgScore ?? '—'}</div>
          <div className="label">Avg form score{windowNote}</div>
        </div>
        <div className="stat-card">
          <div className="value">{activeAssignment ? activeAssignment.sessionsCompleted : '—'}</div>
          <div className="label">Plan workouts done</div>
        </div>
      </div>

      {activeAssignment ? (
        <div className="card" style={{ marginBottom: 14 }}>
          <div className="row between">
            <div>
              <div className="section-title" style={{ marginBottom: 2 }}>
                On plan: {activeAssignment.programName}
              </div>
              <span className="muted">
                Started {formatDate(activeAssignment.startDate)} ·{' '}
                {plural(activeAssignment.sessionsCompleted, 'plan workout')} completed
              </span>
            </div>
            <span className="badge success">active</span>
          </div>
        </div>
      ) : (
        <div className="card" style={{ marginBottom: 14 }}>
          <span className="muted">No active program. Assign one from the Programs page.</span>
        </div>
      )}

      <div className="grid cols-2" style={{ marginBottom: 14 }}>
        <div className="card">
          <h2 className="section-title">Form score over time</h2>
          <Sparkline points={chartData.scores} color="var(--success)" label="per scored workout" />
        </div>
        <div className="card">
          <h2 className="section-title">Reps per session</h2>
          <Sparkline
            points={chartData.reps}
            color="var(--brand)"
            label="rep exercises"
            format={(value) => plural(Math.round(value), 'rep')}
          />
        </div>
        <div className="card">
          <h2 className="section-title">Hold time per session</h2>
          <Sparkline points={chartData.holds} color="var(--brand)" label="plank and wall sit" format={formatDuration} />
        </div>
      </div>

      <div className="card" style={{ padding: 0 }} tabIndex={0} role="region" aria-label="Workouts">
        {sessions.length === 0 ? (
          <p className="empty">No completed workouts yet.</p>
        ) : (
          <table>
            <thead>
              <tr>
                <th scope="col">Exercise</th>
                <th scope="col">Date</th>
                <th scope="col">Output</th>
                <th scope="col">Duration</th>
                <th scope="col">Score</th>
                <th scope="col">
                  <span className="sr-only">Actions</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {sessions.map((session) => (
                <SessionRow
                  key={session.id}
                  session={session}
                  isOpen={detailFor === session.id}
                  detail={detailFor === session.id ? detail : null}
                  onToggle={() => openDetail(session)}
                  fullDetailPlan={fullDetailPlan}
                />
              ))}
            </tbody>
          </table>
        )}
      </div>
    </>
  );
}

function SessionRow({ session, isOpen, detail, onToggle, fullDetailPlan }) {
  const panelId = `session-detail-${session.id}`;
  return (
    <>
      <tr>
        <td style={{ fontWeight: 800 }}>{exerciseLabel(session.exerciseId)}</td>
        <td className="muted nowrap">{session.endedAt ? formatDateTime(session.endedAt) : '—'}</td>
        <td className="nowrap">{formatOutput(session)}</td>
        <td className="muted nowrap">{formatDuration(session.durationSeconds)}</td>
        <td>
          {isScored(session.avgFormScore) ? (
            <span className={`badge ${scoreTone(session.avgFormScore)}`}>{Math.round(session.avgFormScore)}</span>
          ) : (
            '—'
          )}
        </td>
        <td style={{ textAlign: 'right' }}>
          <button
            type="button"
            className="btn secondary small"
            aria-expanded={isOpen}
            aria-controls={panelId}
            onClick={onToggle}
          >
            {isOpen ? 'Hide details' : 'Details'}
          </button>
        </td>
      </tr>
      {isOpen ? (
        <tr id={panelId}>
          <td colSpan={6} style={{ background: 'var(--surface-alt)' }}>
            {!detail ? (
              <span className="muted">Loading breakdown…</span>
            ) : detail.planRequired ? (
              <PlanNotice plan={null} title="Not included in your plan">
                {detail.error}
              </PlanNotice>
            ) : detail.error ? (
              <ErrorBox style={{ marginBottom: 0 }}>{detail.error}</ErrorBox>
            ) : (
              <SessionDetail detail={detail} fullDetailPlan={fullDetailPlan} />
            )}
          </td>
        </tr>
      ) : null}
    </>
  );
}

function SessionDetail({ detail, fullDetailPlan }) {
  const feedback = detail.feedback;
  const repStats = detail.repStats;
  // Summary view: the server sends the top issue and one action, and the rep
  // count without per-rep quality.
  const isSummary = feedback?.fullReview === false;
  const hasRepQuality = repStats?.avgRangeOfMotion != null || repStats?.avgRepDurationMs != null;
  const targetTotal = (detail.targetSets || 1) * (detail.targetReps || 1);
  const compliance = targetTotal > 0 ? Math.round(((detail.totalReps || 0) / targetTotal) * 100) : null;

  return (
    <div style={{ display: 'grid', gap: 12, padding: '6px 0' }}>
      <div className="row" style={{ flexWrap: 'wrap', gap: 18 }}>
        <span className="muted">
          Target{' '}
          <b style={{ color: 'var(--text)' }}>
            {detail.targetSets} × {isHold(detail.exerciseId) ? formatDuration(detail.targetReps) : detail.targetReps}
          </b>
        </span>
        <span className="muted">
          Done <b style={{ color: 'var(--text)' }}>{formatOutput(detail)}</b>
        </span>
        {compliance != null ? (
          <span className={`badge ${compliance >= 90 ? 'success' : compliance >= 60 ? 'warning' : 'danger'}`}>
            {compliance}% compliance
          </span>
        ) : null}
        {detail.usesExternalLoad ? (
          <span className="muted">
            Load <b style={{ color: 'var(--text)' }}>{detail.externalLoadKg}kg</b>
            {detail.estimatedVolumeLoadKg != null ? ` · volume ${detail.estimatedVolumeLoadKg}kg` : ''}
          </span>
        ) : null}
        {repStats?.repCount > 0 && hasRepQuality ? (
          <span className="muted">
            ROM <b style={{ color: 'var(--text)' }}>{repStats.avgRangeOfMotion ?? '--'}°</b> · tempo{' '}
            <b style={{ color: 'var(--text)' }}>
              {repStats.avgRepDurationMs != null ? `${(repStats.avgRepDurationMs / 1000).toFixed(1)}s` : '--'}
            </b>
          </span>
        ) : null}
      </div>

      {feedback ? (
        <>
          <div>
            <span className="badge brand">rating {feedback.overallRating}/100</span>
            <p style={{ marginTop: 8, lineHeight: 1.6 }}>{feedback.summaryText}</p>
          </div>
          {feedback.topErrors?.length ? (
            <div>
              <h3 className="section-title" style={{ fontSize: 13 }}>
                Errors detected
              </h3>
              <div className="row" style={{ flexWrap: 'wrap', gap: 8 }}>
                {feedback.topErrors.map((err) => (
                  <span
                    key={err.code}
                    className={`badge ${err.severity === 'high' ? 'danger' : err.severity === 'low' ? 'success' : 'warning'}`}
                  >
                    {err.label} ×{err.count}
                  </span>
                ))}
              </div>
            </div>
          ) : null}
          {feedback.actionItems?.length ? (
            <div>
              <h3 className="section-title" style={{ fontSize: 13 }}>
                Coaching actions
              </h3>
              <ul style={{ paddingLeft: 18, display: 'grid', gap: 6 }}>
                {feedback.actionItems.map((action) => (
                  <li key={`${action.priority}-${action.title}`} style={{ lineHeight: 1.6 }}>
                    <b>{action.title}</b> — {action.howToFix}
                    {action.cue ? <i style={{ color: 'var(--text-dim)' }}> (&ldquo;{action.cue}&rdquo;)</i> : null}
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
        </>
      ) : (
        <span className="muted">No form review was generated for this session.</span>
      )}

      {isSummary ? (
        <PlanNotice plan={fullDetailPlan} title="Summary view">
          See every issue, all coaching actions and per-rep quality for each client workout.
        </PlanNotice>
      ) : null}
    </div>
  );
}
