import { apiRequest } from './client';
import { buildWsUrl } from './config';

export async function listConversations() {
  return apiRequest('/chat/conversations', { auth: true });
}

export async function getUnreadCount() {
  return apiRequest('/chat/unread-count', { auth: true });
}

export async function getMessages(partnerId, limit = 50) {
  return apiRequest(`/chat/${partnerId}/messages?limit=${limit}`, { auth: true });
}

export async function sendMessage(partnerId, body) {
  return apiRequest(`/chat/${partnerId}/messages`, {
    method: 'POST',
    auth: true,
    body: { body },
  });
}

export function openChatSocket(accessToken) {
  const socket = new WebSocket(buildWsUrl('/ws/chat'));
  socket.addEventListener('open', () => {
    socket.send(JSON.stringify({ type: 'auth', token: accessToken }));
  });
  return socket;
}

export function reportMessage(partnerId, messageId, reason) {
  return apiRequest(`/chat/${partnerId}/report`, {
    auth: true, method: 'POST', body: { messageId, reason },
  });
}

export function listBlocks() {
  return apiRequest('/chat/blocks', { auth: true });
}

export function setBlocked(partnerId, blocked) {
  return apiRequest(`/chat/${partnerId}/block`, { auth: true, method: blocked ? 'POST' : 'DELETE' });
}

export function listChatReports() {
  return apiRequest('/admin/chat/reports', { auth: true });
}

export function moderateReport(id, action) {
  return apiRequest(`/admin/chat/reports/${id}`, { auth: true, method: 'PATCH', body: { action } });
}
