import { getExerciseMetadata, normalizeExerciseId } from '../constants/exercise-metadata';

export { normalizeExerciseId };

export function findLatestSessionForExercise(history = [], exerciseId) {
  const normalized = normalizeExerciseId(exerciseId);
  return history.find((session) => (
    normalizeExerciseId(session.exerciseId) === normalized
    || normalizeExerciseId(session.exerciseName) === normalized
  )) ?? null;
}

export function buildSuggestedRepTarget({
  prediction,
  lastSession,
  fallbackReps = 10,
  exerciseId = lastSession?.exerciseId ?? lastSession?.exerciseName,
}) {
  const meta = getExerciseMetadata(exerciseId);
  const lastReps = Number(lastSession?.reps);
  const baseReps = Number.isFinite(lastReps) && lastReps > 0 ? lastReps : fallbackReps;
  const minimum = meta.measurementType === 'hold' ? 10 : 3;
  const unit = meta.measurementType === 'hold' ? 'seconds' : 'reps';

  if (!prediction) {
    return { targetReps: fallbackReps, label: 'Your target', detail: 'Choose a target for this workout.', unit };
  }
  const { readinessScore: readiness, fatigueLevel: level } = prediction;
  if (level === 'high' || readiness < 48) {
    return {
      targetReps: Math.max(minimum, Math.round(baseReps * 0.6)),
      label: 'Recovery target',
      detail: 'Keep this light and stop early if form drops.',
      unit,
    };
  }

  if (level === 'moderate' || readiness < 72) {
    return {
      targetReps: Math.max(minimum, Math.round(baseReps * 0.85)),
      label: 'Conservative target',
      detail: 'Aim for about 10-15% less than your recent output.',
      unit,
    };
  }

  return {
    targetReps: Math.max(minimum, baseReps + (meta.measurementType === 'hold' ? 5 : baseReps >= 10 ? 2 : 1)),
    label: 'Progress target',
    detail: "Consider matching your last workout if it feels comfortable.",
    unit,
  };
}

export function fatigueLabel(level) {
  // Plain words: testers did not understand "moderate fatigue".
  if (level === 'high') {
    return 'Very tired';
  }
  if (level === 'low') {
    return 'Fresh';
  }
  return 'A bit tired';
}

// The headline leads with what to do, not a technical term.
export function fatigueHeadline(level) {
  if (level === 'high') {
    return "Higher estimated fatigue. Consider a lighter workout or rest.";
  }
  if (level === 'low') {
    return "Lower estimated fatigue. Choose a comfortable pace.";
  }
  return "Moderate estimated fatigue. Consider a lighter workout.";
}

// A form score of 0 (or none) means the camera could not score the set,
// not that the form was bad. Show it as "not scored" instead of 0.
export function isScored(score) {
  return Number(score) > 0;
}
