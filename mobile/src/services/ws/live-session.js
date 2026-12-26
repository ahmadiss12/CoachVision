import { buildWsUrl } from '../api/config';

// On a slow connection the socket can hang for a long time before failing.
const CONNECT_TIMEOUT_MS = 15000;
export const LIVE_TIMEOUT_MESSAGE = "The server didn't answer. Check your internet, then press Play again.";
const LIVE_DROPPED_MESSAGE = 'Lost the connection to the server. Press Play to carry on.';

export function createLiveSessionSocket({
  accessToken,
  onMetrics,
  onStarted,
  onEnded,
  onNoPose,
  onError,
}) {
  let socket = null;
  let opened = false;
  let closedByApp = false;
  let failed = false;

  // Report a dropped connection once, not once per error and close event.
  const reportDropped = () => {
    if (failed || closedByApp) {
      return;
    }
    failed = true;
    onError?.(LIVE_DROPPED_MESSAGE);
  };

  const connect = () =>
    new Promise((resolve, reject) => {
      try {
        const url = buildWsUrl('/ws/live');
        socket = new WebSocket(url);
      } catch (error) {
        reject(error);
        return;
      }

      const timer = setTimeout(() => {
        if (!opened) {
          closedByApp = true;
          socket?.close();
          reject(new Error(LIVE_TIMEOUT_MESSAGE));
        }
      }, CONNECT_TIMEOUT_MS);

      socket.onopen = () => {
        clearTimeout(timer);
        socket.send(JSON.stringify({ type: 'auth', token: accessToken }));
        opened = true;
        resolve();
      };

      socket.onerror = () => {
        if (!opened) {
          clearTimeout(timer);
          reject(new Error("Couldn't reach the server. Check your internet, then press Play again."));
          return;
        }
        reportDropped();
      };

      socket.onmessage = (event) => {
        try {
          const payload = JSON.parse(event.data);
          switch (payload.type) {
            case 'started':
              onStarted?.(payload);
              break;
            case 'metrics':
              onMetrics?.(payload);
              break;
            case 'noPose':
              onNoPose?.(payload);
              break;
            case 'ended':
              onEnded?.(payload);
              break;
            case 'error':
              onError?.(payload.message || 'Live session error.', payload.code);
              break;
            default:
              break;
          }
        } catch {
          onError?.('Received invalid realtime payload.');
        }
      };

      socket.onclose = () => {
        if (!opened) {
          clearTimeout(timer);
          reject(new Error("Couldn't reach the server. Check your internet, then press Play again."));
          return;
        }
        reportDropped();
      };
    });

  const send = (payload) => {
    if (!socket || socket.readyState !== WebSocket.OPEN) {
      return false;
    }
    if (socket.bufferedAmount > 1_000_000) {
      return false;
    }
    socket.send(JSON.stringify(payload));
    return true;
  };

  const isOpen = () => socket?.readyState === WebSocket.OPEN;

  const close = () => {
    closedByApp = true;
    if (socket && socket.readyState <= WebSocket.OPEN) {
      socket.close();
    }
  };

  return {
    connect,
    send,
    isOpen,
    close,
  };
}
