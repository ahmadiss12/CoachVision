const API_ORIGIN = process.env.NEXT_PUBLIC_API_ORIGIN || 'http://127.0.0.1:8001';
const API_PREFIX = '/v1';

export class ApiError extends Error {
  constructor(message, status, details = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.details = details;
  }
}

const TOKENS_KEY = 'coachvision.tokens';

export function loadTokens() {
  if (typeof window === 'undefined') return null;
  try {
    return JSON.parse(window.localStorage.getItem(TOKENS_KEY)) || null;
  } catch {
    return null;
  }
}

export function saveTokens(tokens) {
  if (typeof window === 'undefined') return;
  if (tokens) {
    window.localStorage.setItem(TOKENS_KEY, JSON.stringify(tokens));
  } else {
    window.localStorage.removeItem(TOKENS_KEY);
  }
}

async function rawRequest(path, { method = 'GET', body, accessToken } = {}) {
  const headers = { Accept: 'application/json' };
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  if (accessToken) headers.Authorization = `Bearer ${accessToken}`;

  let response;
  try {
    response = await fetch(`${API_ORIGIN}${API_PREFIX}${path}`, {
      method,
      headers,
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
  } catch {
    // The browser's own text here is "Failed to fetch", which tells people nothing.
    throw new ApiError("Can't reach CoachVision. Check your internet connection and try again.", 0, null);
  }

  let payload = null;
  const contentType = response.headers.get('content-type') || '';
  if (contentType.includes('application/json')) {
    payload = await response.json();
  }
  if (!response.ok) {
    const message =
      (payload && typeof payload.detail === 'string' && payload.detail) ||
      // Validation errors arrive as a list; the first one says what to fix.
      (payload && Array.isArray(payload.detail) && payload.detail[0]?.msg) ||
      (response.status >= 500
        ? 'CoachVision is having trouble right now. Try again in a minute.'
        : `Request failed (${response.status})`);
    throw new ApiError(message, response.status, payload);
  }
  return payload;
}

async function refreshTokens() {
  const tokens = loadTokens();
  if (!tokens?.refreshToken) return null;
  try {
    const pair = await rawRequest('/auth/refresh', {
      method: 'POST',
      body: { refresh_token: tokens.refreshToken },
    });
    const next = { accessToken: pair.access_token, refreshToken: pair.refresh_token };
    saveTokens(next);
    return next;
  } catch {
    saveTokens(null);
    return null;
  }
}

/** Authenticated request with automatic one-shot refresh on 401. */
export async function api(path, options = {}) {
  const tokens = loadTokens();
  try {
    return await rawRequest(path, { ...options, accessToken: tokens?.accessToken });
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) {
      const next = await refreshTokens();
      if (next) {
        return rawRequest(path, { ...options, accessToken: next.accessToken });
      }
    }
    throw err;
  }
}

/** ws:// (or wss://) URL for a backend WebSocket path, with the access token attached. */
export function buildWsUrl(path, params = {}) {
  const wsBase = API_ORIGIN.replace(/^http/i, 'ws');
  const url = new URL(`${wsBase}${API_PREFIX}${path}`);
  const tokens = loadTokens();
  if (tokens?.accessToken) {
    url.searchParams.set('token', tokens.accessToken);
  }
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null) {
      url.searchParams.set(key, String(value));
    }
  }
  return url.toString();
}

export async function login(email, password) {
  const pair = await rawRequest('/auth/login', {
    method: 'POST',
    body: { email, password },
  });
  saveTokens({ accessToken: pair.access_token, refreshToken: pair.refresh_token });
  return api('/users/me');
}

export function logout() {
  saveTokens(null);
}

/** Step 1 of a forgotten password: email a 6-digit code. Resolves to { detail }. */
export function requestPasswordReset(email) {
  return rawRequest('/auth/password/forgot', { method: 'POST', body: { email } });
}

/** Step 2: set a new password with the emailed code. Resolves to { detail }. */
export function resetPassword({ email, code, newPassword }) {
  return rawRequest('/auth/password/reset', {
    method: 'POST',
    body: { email, code, new_password: newPassword },
  });
}
