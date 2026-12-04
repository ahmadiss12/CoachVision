// One way to show dates, times and durations everywhere on the dashboard.
// Same rules as mobile/src/services/format.js, so the app and the web read alike.
// Day before month ("Mon 23 Nov"), as people read dates in Lebanon.

const WEEKDAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/** A Date from a Date, a timestamp, an ISO string, or "YYYY-MM-DD" (read as a local day). Null if invalid. */
export function toDate(value) {
  if (value === null || value === undefined || value === '') {
    return null;
  }
  if (value instanceof Date) {
    return Number.isNaN(value.getTime()) ? null : value;
  }
  if (typeof value === 'string') {
    const day = /^(\d{4})-(\d{2})-(\d{2})$/.exec(value);
    if (day) {
      return new Date(Number(day[1]), Number(day[2]) - 1, Number(day[3]));
    }
  }
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? null : date;
}

function startOfDay(date) {
  return new Date(date.getFullYear(), date.getMonth(), date.getDate());
}

/** "1:07 PM", or "--" when the value is not a date. */
export function formatTime(value) {
  const date = toDate(value);
  if (!date) {
    return '--';
  }
  const hours = date.getHours();
  const minutes = String(date.getMinutes()).padStart(2, '0');
  return `${hours % 12 || 12}:${minutes} ${hours < 12 ? 'AM' : 'PM'}`;
}

/** "Mon 23 Nov", with the year added when it is not this year. */
export function formatDate(value, now = new Date()) {
  const date = toDate(value);
  if (!date) {
    return '--';
  }
  const base = `${WEEKDAYS[date.getDay()]} ${date.getDate()} ${MONTHS[date.getMonth()]}`;
  return date.getFullYear() === now.getFullYear() ? base : `${base} ${date.getFullYear()}`;
}

/** "14 Mar 1999": a calendar date where the weekday adds nothing, like a birthday. */
export function formatBirthDate(value) {
  const date = toDate(value);
  if (!date) {
    return '--';
  }
  return `${date.getDate()} ${MONTHS[date.getMonth()]} ${date.getFullYear()}`;
}

/** "Today", "Yesterday", or "Mon 23 Nov": a day without the time. */
export function formatDay(value, now = new Date()) {
  const date = toDate(value);
  if (!date) {
    return '--';
  }
  const diff = Math.round((startOfDay(now) - startOfDay(date)) / 86400000);
  return diff === 0 ? 'Today' : diff === 1 ? 'Yesterday' : formatDate(date, now);
}

/** "Today, 1:07 PM", "Yesterday, 9:11 PM", "Mon 23 Nov, 7:11 PM". */
export function formatDateTime(value, now = new Date()) {
  const date = toDate(value);
  if (!date) {
    return '--';
  }
  const diff = Math.round((startOfDay(now) - startOfDay(date)) / 86400000);
  const day = diff === 0 ? 'Today' : diff === 1 ? 'Yesterday' : formatDate(date, now);
  return `${day}, ${formatTime(date)}`;
}

/** "45s", "9m", "9m 20s", "1h 05m". */
export function formatDuration(totalSeconds) {
  const seconds = Math.max(0, Math.round(Number(totalSeconds) || 0));
  if (seconds < 60) {
    return `${seconds}s`;
  }
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const rest = seconds % 60;
  if (hours > 0) {
    return `${hours}h ${String(minutes).padStart(2, '0')}m`;
  }
  return rest === 0 ? `${minutes}m` : `${minutes}m ${rest}s`;
}

/** "1 workout", "5 workouts", "0 workouts". Pass the plural when it is not word + "s". */
export function plural(count, word, pluralWord = `${word}s`) {
  const n = Number(count) || 0;
  return `${n} ${n === 1 ? word : pluralWord}`;
}
