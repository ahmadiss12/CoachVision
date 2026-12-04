// The exercises CoachVision can track, with the names the app shows.
// load: can be done with added weight. hold: counted in seconds held, not reps.

export const EXERCISE_CATALOG = [
  { id: 'squat', label: 'Squat', load: true },
  { id: 'pushup', label: 'Push-up' },
  { id: 'lunge', label: 'Lunge', load: true },
  { id: 'deadlift', label: 'Deadlift', load: true },
  { id: 'bicep_curl', label: 'Bicep curl', load: true },
  { id: 'shoulder_press', label: 'Shoulder press', load: true },
  { id: 'situp', label: 'Sit-up' },
  { id: 'jumping_jack', label: 'Jumping jack' },
  { id: 'high_knees', label: 'High knees' },
  { id: 'mountain_climber', label: 'Mountain climber' },
  { id: 'plank', label: 'Plank', hold: true },
  { id: 'wall_sit', label: 'Wall sit', hold: true },
];

const BY_ID = new Map(EXERCISE_CATALOG.map((entry) => [entry.id, entry]));

export function exerciseMeta(id) {
  return BY_ID.get(String(id || '')) || null;
}

/** "Bicep curl"; an unknown id reads as words ("hip_thrust" -> "Hip thrust"). */
export function exerciseLabel(id) {
  const known = BY_ID.get(String(id || ''));
  if (known) return known.label;
  const words = String(id || '').replace(/_/g, ' ').trim();
  return words ? words.charAt(0).toUpperCase() + words.slice(1) : 'Workout';
}

/** True for exercises measured in seconds held (plank, wall sit). */
export function isHold(id) {
  return Boolean(BY_ID.get(String(id || ''))?.hold);
}
