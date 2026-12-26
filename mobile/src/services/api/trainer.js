import { apiRequest } from './client';

// --- Trainer side ---

export async function createInvite({ email = null, expiresInDays = 7 } = {}) {
  return apiRequest('/trainer/invites', {
    method: 'POST',
    auth: true,
    body: { email: email || null, expiresInDays },
  });
}

export async function listInvites() {
  return apiRequest('/trainer/invites', { auth: true });
}

export async function revokeInvite(inviteId) {
  return apiRequest(`/trainer/invites/${inviteId}`, {
    method: 'DELETE',
    auth: true,
  });
}

export async function listClients() {
  return apiRequest('/trainer/clients', { auth: true });
}

export async function listClientSessions(clientId) {
  return apiRequest(`/trainer/clients/${clientId}/sessions`, { auth: true });
}

/** A client's completed-workout totals, windowed by the trainer's plan. */
export async function getClientSessionStats(clientId) {
  return apiRequest(`/trainer/clients/${clientId}/sessions/stats`, { auth: true });
}

export async function getClientSessionDetail(clientId, sessionId) {
  return apiRequest(`/trainer/clients/${clientId}/sessions/${sessionId}`, { auth: true });
}

export async function endClientLink(clientId) {
  return apiRequest(`/trainer/clients/${clientId}`, {
    method: 'DELETE',
    auth: true,
  });
}

// --- Client side ---

export async function acceptInvite(token, sharingAccepted) {
  return apiRequest('/invites/accept', {
    method: 'POST',
    auth: true,
    body: { token, sharingAccepted },
  });
}

export async function unlinkTrainer(trainerId) {
  return apiRequest(`/me/trainers/${trainerId}`, { auth: true, method: 'DELETE' });
}

export async function listMyTrainers() {
  return apiRequest('/me/trainers', { auth: true });
}

// --- Invite codes ---
// Codes are 8 characters from this alphabet, shown as "K7QF-4MZ2". The server
// accepts any case, spaces and dashes, and older long codes typed exactly.
export const INVITE_ALPHABET = 'ABCDEFGHJKMNPQRSTUVWXYZ23456789';

/** What the code field shows while typing: capitals, and the dash added after 4 characters. */
export function formatInviteCodeInput(text) {
  const raw = String(text ?? '');
  const compact = raw.replace(/[\s\-‐-―−]/g, '').toUpperCase();
  // An older long code (or anything that isn't a short code) is left as typed.
  if (compact.length > 8 || /[^A-Z0-9]/.test(compact)) {
    return raw;
  }
  return compact.length > 4 ? `${compact.slice(0, 4)}-${compact.slice(4)}` : compact;
}

/** The message sent with Share for an invite code. */
export function inviteShareMessage(code) {
  return `Join me on CoachVision! Your invite code is ${code}\nOpen CoachVision → Profile → My coach and enter this code.`;
}
