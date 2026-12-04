import { apiRequest } from './client';

// --- Weekdays ---
// A program's dayIndex is a weekday: 1 = Monday ... 7 = Sunday, 8 = Monday of week 2,
// up to weeks * 7. Assignments start on a Monday, so the days line up with the calendar.

export const WEEKDAY_NAMES = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];
export const WEEKDAY_SHORT = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];

/** { week: 1-based week number, weekday: 0 = Monday ... 6 = Sunday } */
export function splitDayIndex(dayIndex) {
  const zeroBased = Math.max(0, Number(dayIndex) - 1);
  return { week: Math.floor(zeroBased / 7) + 1, weekday: zeroBased % 7 };
}

export function toDayIndex(week, weekday) {
  return (week - 1) * 7 + weekday + 1;
}

/** "Monday" for a 1-week program, "Week 2 · Monday" when it has more weeks. */
export function dayTitle(dayIndex, weeks) {
  const { week, weekday } = splitDayIndex(dayIndex);
  return weeks > 1 ? `Week ${week} · ${WEEKDAY_NAMES[weekday]}` : WEEKDAY_NAMES[weekday];
}

/** "Week 1 Monday": the spoken name of a day, used in button names. */
export function daySpokenName(dayIndex) {
  const { week, weekday } = splitDayIndex(dayIndex);
  return `Week ${week} ${WEEKDAY_NAMES[weekday]}`;
}

/** "Mon, Wed, Fri" or "Week 1: Wed · Week 2: Mon" for the days that have exercises. */
export function describeTrainingDays(program) {
  const weeks = Math.max(1, Number(program?.weeks) || 1);
  const indexes = (program?.days || [])
    .filter((day) => (day.exercises || []).length > 0)
    .map((day) => day.dayIndex)
    .sort((a, b) => a - b);
  if (indexes.length === 0) {
    return 'No training days yet';
  }
  if (weeks === 1) {
    return indexes.map((index) => WEEKDAY_SHORT[splitDayIndex(index).weekday]).join(', ');
  }
  const byWeek = new Map();
  indexes.forEach((index) => {
    const { week, weekday } = splitDayIndex(index);
    byWeek.set(week, [...(byWeek.get(week) || []), WEEKDAY_SHORT[weekday]]);
  });
  return [...byWeek.entries()].map(([week, names]) => `Week ${week}: ${names.join(', ')}`).join(' · ');
}

// --- Trainer side ---

export async function createProgram(payload) {
  return apiRequest('/trainer/programs', {
    method: 'POST',
    auth: true,
    body: payload,
  });
}

export async function updateProgram(programId, payload) {
  return apiRequest(`/trainer/programs/${programId}`, {
    method: 'PUT',
    auth: true,
    body: payload,
  });
}

export async function listPrograms() {
  return apiRequest('/trainer/programs', { auth: true });
}

/** One of the trainer's programs (read from the list; there is no single-program endpoint). */
export async function getProgram(programId) {
  const programs = await listPrograms();
  const program = (programs || []).find((item) => item.id === programId);
  if (!program) {
    const error = new Error('This program was not found. It may have been deleted.');
    error.status = 404;
    throw error;
  }
  return program;
}

export async function deleteProgram(programId) {
  return apiRequest(`/trainer/programs/${programId}`, {
    method: 'DELETE',
    auth: true,
  });
}

export async function assignProgram(programId, clientId, startDate = null) {
  return apiRequest(`/trainer/programs/${programId}/assign`, {
    method: 'POST',
    auth: true,
    body: { clientId, startDate },
  });
}

export async function listClientAssignments(clientId) {
  return apiRequest(`/trainer/clients/${clientId}/assignments`, { auth: true });
}

export async function cancelAssignment(assignmentId) {
  return apiRequest(`/trainer/assignments/${assignmentId}`, {
    method: 'DELETE',
    auth: true,
  });
}

// --- Client side ---

export async function getTodayPlan() {
  return apiRequest('/me/plan/today', { auth: true });
}
