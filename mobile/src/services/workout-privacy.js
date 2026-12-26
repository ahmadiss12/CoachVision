// A grant is valid only for the exact in-memory session returned by startWorkout.
const granted = new WeakSet();

export function grantLiveConsent(session) {
    if (session?.sessionId) granted.add(session);
}

export function hasLiveConsent(session) {
    return granted.has(session);
}

export function revokeLiveConsent(session) {
    granted.delete(session);
}

export function readinessAnswers({ sleep, soreness, stress }) {
    if (!/^\d{1,2}([.,]\d{1,2})?$/.test(sleep)
        || !/^[1-5]$/.test(soreness) || !/^[1-5]$/.test(stress)) return null;
    const sleepHours = Number(sleep.replace(',', '.'));
    if (sleepHours > 16) return null;
    return { sleepHours, muscleSoreness: Number(soreness), stress: Number(stress) };
}
