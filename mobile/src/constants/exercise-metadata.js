// Where to put the phone. Reps are counted from joint angles, which the camera
// can only see from the right side.
const CAMERA_SIDE = 'Stand sideways to the phone, with your whole body in view.';
const CAMERA_FLOOR = 'Put the phone low beside you, so it sees you from the side, head to feet.';
const CAMERA_FACING = 'Face the phone, with your whole body in view.';

export const exerciseMetadata = {
  squat: {
    label: 'Squat',
    cameraTip: CAMERA_SIDE,
    measurementType: 'reps',
    metricLabel: 'REPS',
    targetLabel: 'Target reps',
    supportsExternalLoad: true,
  },
  pushup: {
    label: 'Push-up',
    cameraTip: CAMERA_FLOOR,
    measurementType: 'reps',
    metricLabel: 'REPS',
    targetLabel: 'Target reps',
    supportsExternalLoad: false,
  },
  lunge: {
    label: 'Lunge',
    cameraTip: CAMERA_SIDE,
    measurementType: 'reps',
    metricLabel: 'REPS',
    targetLabel: 'Target reps',
    supportsExternalLoad: true,
  },
  deadlift: {
    label: 'Deadlift',
    cameraTip: CAMERA_SIDE,
    measurementType: 'reps',
    metricLabel: 'REPS',
    targetLabel: 'Target reps',
    supportsExternalLoad: true,
  },
  plank: {
    label: 'Plank',
    cameraTip: CAMERA_FLOOR,
    measurementType: 'hold',
    metricLabel: 'SEC',
    targetLabel: 'Target seconds',
    supportsExternalLoad: false,
  },
  bicep_curl: {
    label: 'Bicep Curl',
    cameraTip: CAMERA_FACING,
    measurementType: 'reps',
    metricLabel: 'REPS',
    targetLabel: 'Target reps',
    supportsExternalLoad: true,
  },
  shoulder_press: {
    label: 'Shoulder Press',
    cameraTip: CAMERA_FACING,
    measurementType: 'reps',
    metricLabel: 'REPS',
    targetLabel: 'Target reps',
    supportsExternalLoad: true,
  },
  situp: {
    label: 'Sit-Up',
    cameraTip: CAMERA_FLOOR,
    measurementType: 'reps',
    metricLabel: 'REPS',
    targetLabel: 'Target reps',
    supportsExternalLoad: false,
  },
  jumping_jack: {
    label: 'Jumping Jack',
    cameraTip: CAMERA_FACING,
    measurementType: 'reps',
    metricLabel: 'REPS',
    targetLabel: 'Target reps',
    supportsExternalLoad: false,
  },
  high_knees: {
    label: 'High Knees',
    cameraTip: CAMERA_FACING,
    measurementType: 'reps',
    metricLabel: 'REPS',
    targetLabel: 'Target reps',
    supportsExternalLoad: false,
  },
  mountain_climber: {
    label: 'Mountain Climber',
    cameraTip: CAMERA_FLOOR,
    measurementType: 'reps',
    metricLabel: 'REPS',
    targetLabel: 'Target reps',
    supportsExternalLoad: false,
  },
  wall_sit: {
    label: 'Wall Sit',
    cameraTip: CAMERA_FLOOR,
    measurementType: 'hold',
    metricLabel: 'SEC',
    targetLabel: 'Target seconds',
    supportsExternalLoad: false,
  },
};

export function normalizeExerciseId(value) {
  return String(value || '')
    .trim()
    .toLowerCase()
    .replace(/[\s-]+/g, '_');
}

export function getExerciseMetadata(exerciseId) {
  const normalized = normalizeExerciseId(exerciseId);
  return exerciseMetadata[normalized] ?? {
    label: normalized || 'Workout',
    cameraTip: 'Stand back so your whole body is in view.',
    measurementType: 'reps',
    metricLabel: 'REPS',
    targetLabel: 'Target reps',
    supportsExternalLoad: false,
  };
}

export function supportsExternalLoad(exerciseId) {
  return getExerciseMetadata(exerciseId).supportsExternalLoad === true;
}
