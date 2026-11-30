import { apiRequest } from './client';

function toSessionShape(payload) {
  return {
    id: payload.id,
    exerciseId: payload.exerciseId ?? payload.exercise_id,
    difficulty: payload.difficulty,
    status: payload.status,
    targetSets: payload.targetSets ?? payload.target_sets ?? 0,
    targetReps: payload.targetReps ?? payload.target_reps ?? 0,
    externalLoadKg: payload.externalLoadKg ?? payload.external_load_kg ?? null,
    bodyWeightKg: payload.bodyWeightKg ?? payload.body_weight_kg ?? null,
    totalReps: payload.totalReps ?? payload.total_reps ?? 0,
    avgFormScore: payload.avgFormScore ?? payload.avg_form_score ?? null,
    durationSeconds: payload.durationSeconds ?? payload.duration_seconds ?? null,
    createdAt: payload.createdAt ?? payload.created_at,
    startedAt: payload.startedAt ?? payload.started_at ?? null,
    endedAt: payload.endedAt ?? payload.ended_at ?? null,
  };
}

function toFeedbackShape(payload) {
  return {
    id: payload.id,
    sessionId: payload.sessionId ?? payload.session_id,
    exerciseId: payload.exerciseId ?? payload.exercise_id,
    overallRating: payload.overallRating ?? payload.overall_rating ?? 0,
    summaryText: payload.summaryText ?? payload.summary_text ?? '',
    errorsCount: payload.errorsCount ?? payload.errors_count ?? 0,
    topErrors: payload.topErrors ?? payload.top_errors ?? [],
    errorBreakdown: payload.errorBreakdown ?? payload.error_breakdown ?? {},
    actionItems: payload.actionItems ?? payload.action_items ?? [],
    confidenceOverall: payload.confidenceOverall ?? payload.confidence_overall ?? null,
    signalsUsed: payload.signalsUsed ?? payload.signals_used ?? {},
    version: payload.version,
    generatedAt: payload.generatedAt ?? payload.generated_at,
    updatedAt: payload.updatedAt ?? payload.updated_at,
    // False when the plan only includes the short review (top issue, one cue).
    fullReview: (payload.fullReview ?? payload.full_review) !== false,
  };
}

export async function createSession({
  exerciseId,
  targetSets = 1,
  targetReps = 1,
  difficulty = 'beginner',
  externalLoadKg = null,
  bodyWeightKg = null,
  assignmentId = null,
}) {
  const payload = await apiRequest('/sessions', {
    method: 'POST',
    auth: true,
    body: { exerciseId, targetSets, targetReps, difficulty, externalLoadKg, bodyWeightKg, assignmentId },
  });
  return toSessionShape(payload);
}

export async function getSession(sessionId) {
  const payload = await apiRequest(`/sessions/${sessionId}`, { auth: true });
  return toSessionShape(payload);
}

function toSessionStatsShape(payload) {
  return {
    total: payload.totalCompleted ?? payload.total_completed ?? 0,
    visible: payload.visibleCompleted ?? payload.visible_completed ?? 0,
    // Days of history the plan shows; null means all of it.
    historyDays: payload.historyDays ?? payload.history_days ?? null,
  };
}

/** Completed-workout totals, including sessions the plan's history window hides. */
export async function getSessionStats() {
  const payload = await apiRequest('/sessions/stats', { auth: true });
  return toSessionStatsShape(payload);
}

export async function listSessions() {
  const payload = await apiRequest('/sessions', { auth: true });
  return Array.isArray(payload) ? payload.map(toSessionShape) : [];
}

export async function startSession(sessionId) {
  const payload = await apiRequest(`/sessions/${sessionId}/start`, {
    method: 'POST',
    auth: true,
  });
  return toSessionShape(payload);
}

export async function endSession(sessionId, summary = {}) {
  const payload = await apiRequest(`/sessions/${sessionId}/end`, {
    method: 'POST',
    auth: true,
    body: {
      totalReps: summary.totalReps ?? summary.total_reps ?? 0,
      avgFormScore: summary.avgFormScore ?? summary.avg_form_score ?? null,
      externalLoadKg: summary.externalLoadKg ?? summary.external_load_kg ?? null,
      bodyWeightKg: summary.bodyWeightKg ?? summary.body_weight_kg ?? null,
    },
  });
  return toSessionShape(payload);
}

export async function getSessionFeedback(sessionId) {
  const payload = await apiRequest(`/sessions/${sessionId}/feedback`, { auth: true });
  return toFeedbackShape(payload);
}

/** Full review of one of your own finished workouts (same breakdown a coach sees). */
export async function getMySessionBreakdown(sessionId) {
  return apiRequest(`/sessions/${sessionId}/breakdown`, { auth: true });
}
