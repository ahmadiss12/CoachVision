import { buildApiUrl } from './config';

let authTokens = null;

export class ApiError extends Error {
  constructor(message, status, details = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.details = details;
  }
}

export function setApiAuthTokens(tokens) {
  authTokens = tokens;
}

export function clearApiAuthTokens() {
  authTokens = null;
}

async function parseResponse(response) {
  // 204/205 carry no body, but FastAPI still labels them application/json.
  // Calling response.json() on an empty body throws, which would surface a
  // successful delete as a failure.
  if (response.status === 204 || response.status === 205) {
    return null;
  }
  const text = await response.text();
  if (!text) {
    return null;
  }
  const contentType = response.headers.get('content-type') || '';
  if (contentType.includes('application/json')) {
    try {
      return JSON.parse(text);
    } catch {
      return text;
    }
  }
  return text;
}

// Shown instead of the browser's raw "Failed to fetch" / "Network request failed".
export const NETWORK_ERROR_MESSAGE = "Can't reach CoachVision. Check your internet connection and try again.";
const SERVER_ERROR_MESSAGE = 'CoachVision is having trouble right now. Try again in a minute.';

// React Native's fetch has no time limit: one request lost in a network drop
// would wait forever (a blank screen at start-up). Give up after this long.
// Long enough for a slow connection or a server that is waking up.
export const REQUEST_TIMEOUT_MS = 45000;

function getErrorMessage(payload, fallback) {
  if (!payload) {
    return fallback;
  }
  if (typeof payload === 'string') {
    return payload;
  }
  if (typeof payload.detail === 'string') {
    return payload.detail;
  }
  return fallback;
}

export async function apiRequest(path, options = {}) {
  const {
    method = 'GET',
    body,
    headers = {},
    auth = false,
    signal,
    timeoutMs = REQUEST_TIMEOUT_MS,
  } = options;
  const requestHeaders = {
    Accept: 'application/json',
    ...headers,
  };

  if (body !== undefined) {
    requestHeaders['Content-Type'] = 'application/json';
  }
  if (auth && authTokens?.accessToken) {
    requestHeaders.Authorization = `Bearer ${authTokens.accessToken}`;
  }

  // Our own controller, so the time limit works alongside a caller's signal.
  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);
  const onCallerAbort = () => controller.abort();
  if (signal) {
    if (signal.aborted) {
      controller.abort();
    } else {
      signal.addEventListener('abort', onCallerAbort);
    }
  }

  let response;
  let payload;
  try {
    response = await fetch(buildApiUrl(path), {
      method,
      headers: requestHeaders,
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });
    payload = await parseResponse(response);
  } catch (err) {
    if (err?.name === 'AbortError' && !timedOut) {
      throw err;
    }
    throw new ApiError(NETWORK_ERROR_MESSAGE, 0, null);
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener?.('abort', onCallerAbort);
  }

  if (!response.ok) {
    const fallback = response.status >= 500 ? SERVER_ERROR_MESSAGE : `Request failed (${response.status})`;
    throw new ApiError(getErrorMessage(payload, fallback), response.status, payload);
  }
  return payload;
}
