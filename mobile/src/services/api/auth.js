import { apiRequest } from './client';

function normalizeTokenPair(payload) {
  return {
    accessToken: payload.access_token ?? payload.accessToken,
    refreshToken: payload.refresh_token ?? payload.refreshToken,
    tokenType: payload.token_type ?? payload.tokenType ?? 'bearer',
  };
}

export async function registerUser({ email, password, displayName, role = 'client', age, privacyAccepted, termsAccepted }) {
  const payload = await apiRequest('/auth/register', {
    method: 'POST',
    body: {
      email,
      password,
      age,
      privacy_accepted: privacyAccepted,
      terms_accepted: termsAccepted,
      display_name: displayName,
      role,
    },
  });
  return normalizeTokenPair(payload);
}

export async function loginUser({ email, password }) {
  const payload = await apiRequest('/auth/login', {
    method: 'POST',
    body: { email, password },
  });
  return normalizeTokenPair(payload);
}

export async function refreshAuthToken(refreshToken) {
  const payload = await apiRequest('/auth/refresh', {
    method: 'POST',
    body: { refresh_token: refreshToken },
  });
  return normalizeTokenPair(payload);
}

export async function logoutUser() {
  await apiRequest('/auth/logout', {
    method: 'POST',
    auth: true,
  });
}

/** Returns a fresh token pair: the server ends every other session. */
export async function changePassword({ currentPassword, newPassword }) {
  const payload = await apiRequest('/auth/password/change', {
    method: 'POST',
    auth: true,
    body: { current_password: currentPassword, new_password: newPassword },
  });
  return normalizeTokenPair(payload);
}

/** Emails a 6-digit code if the account exists. The reply is the same either way. */
export async function requestPasswordReset(email) {
  const payload = await apiRequest('/auth/password/forgot', {
    method: 'POST',
    body: { email },
  });
  return payload?.detail ?? '';
}

export async function resetPassword({ email, code, newPassword }) {
  const payload = await apiRequest('/auth/password/reset', {
    method: 'POST',
    body: { email, code, new_password: newPassword },
  });
  return payload?.detail ?? '';
}
