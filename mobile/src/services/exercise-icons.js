// One picture per exercise, so lists of workouts are easy to scan.
// Names come from MaterialCommunityIcons (@expo/vector-icons).

const ICONS = {
    squat: 'human-capacity-decrease',
    pushup: 'gymnastics',
    lunge: 'walk',
    deadlift: 'weight',
    plank: 'timer-sand',
    bicep_curl: 'arm-flex',
    shoulder_press: 'weight-lifter',
    situp: 'seat-recline-normal',
    jumping_jack: 'human-handsup',
    high_knees: 'run',
    mountain_climber: 'run-fast',
    wall_sit: 'wall',
};

/** Icon for an exercise id ("bicep_curl") or name ("Bicep curl"); a dumbbell if unknown. */
export function exerciseIcon(exercise) {
    const key = String(exercise ?? '').trim().toLowerCase().replace(/[\s-]+/g, '_').replace(/^push_up$/, 'pushup').replace(/^sit_up$/, 'situp');
    return ICONS[key] ?? 'dumbbell';
}
