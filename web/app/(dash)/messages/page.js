'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { api, openSocket } from '@/lib/api';
import { useAuth } from '@/lib/auth-context';
import { formatDateTime } from '@/lib/format';
import { ErrorBox } from '@/components/ErrorBox';

export default function MessagesPage() {
  const { user } = useAuth();
  const [conversations, setConversations] = useState([]);
  const [activePartner, setActivePartner] = useState(null);
  const [messages, setMessages] = useState([]);
  const [draft, setDraft] = useState('');
  const [isSending, setIsSending] = useState(false);
  const [error, setError] = useState(null);
  const [blocks, setBlocks] = useState([]);
  const [report, setReport] = useState(null);
  const [reason, setReason] = useState('');
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState('');
  const bottomRef = useRef(null);
  const activePartnerRef = useRef(null);
  const selectPartner = useCallback((partner) => {
    activePartnerRef.current = partner;
    setActivePartner(partner);
  }, []);

  const refreshConversations = useCallback((quiet) => {
    api('/chat/conversations')
      .then(setConversations)
      .catch((err) => quiet !== true && setError(err?.message || 'Failed to load conversations.'));
  }, []);

  // Loading a thread also marks it as read, so its unread badge clears.
  const loadThread = useCallback(
    (partner) =>
      api(`/chat/${partner.partnerId}/messages`).then((rows) => {
        if (activePartnerRef.current !== partner) return;
        // Unchanged messages keep the same list, so the thread does not scroll while someone reads it.
        setMessages((prev) => (JSON.stringify(prev) === JSON.stringify(rows) ? prev : rows));
        refreshConversations(true);
      }),
    [refreshConversations],
  );

  useEffect(() => {
    refreshConversations();
    api('/chat/blocks').then(setBlocks).catch((err) => setError(err.message));
  }, [refreshConversations]);

  const toggleBlock = async (partner, block) => {
    const warning = block
      ? `Block ${partner.partnerName}? This ends coaching, stops messaging and prevents new links. Report any messages before blocking.`
      : `Unblock ${partner.partnerName}? A new invite is required to reconnect.`;
    if (!window.confirm(warning)) return;
    setBusy(true);
    setError(null);
    setNotice('');
    try {
      await api(`/chat/${partner.partnerId}/block`, { method: block ? 'POST' : 'DELETE' });
      if (block) {
        setBlocks((rows) => [...rows, { partnerId: partner.partnerId, partnerName: partner.partnerName }]);
        selectPartner(null);
        setMessages([]);
        setDraft('');
        setConversations((rows) => rows.filter((row) => row.partnerId !== partner.partnerId));
      } else {
        setBlocks((rows) => rows.filter((row) => row.partnerId !== partner.partnerId));
      }
      setNotice(block ? 'User blocked. Coaching has ended.' : 'User unblocked.');
      refreshConversations();
    } catch (err) {
      setError(err.message || 'Could not update block.');
    } finally {
      setBusy(false);
    }
  };

  const submitReport = async (event) => {
    event.preventDefault();
    if (busy || !reason.trim() || !report) return;
    setBusy(true);
    setError(null);
    setNotice('');
    try {
      await api(`/chat/${report.senderId}/report`, {
        method: 'POST', body: { messageId: report.id, reason: reason.trim() },
      });
      setNotice('Report sent to moderators.');
      setReport(null);
      setReason('');
    } catch (err) {
      setError(err.message || 'Could not send report.');
    } finally {
      setBusy(false);
    }
  };

  const openConversation = useCallback((partner) => {
    setReport(null);
    setReason('');
    setDraft('');
    setNotice('');
    setError(null);
    selectPartner(partner);
    setMessages([]);
    loadThread(partner).catch((err) => setError(err?.message || 'Failed to load messages.'));
  }, [loadThread, selectPartner]);

  // Live delivery: one chat socket for the whole page, with a slow check as a safety net.
  useEffect(() => {
    const sync = () => {
      const partner = activePartnerRef.current;
      if (partner && !document.hidden) loadThread(partner).catch(() => undefined);
      else refreshConversations(true);
    };
    const socket = openSocket('/ws/chat');
    socket.onmessage = (event) => {
      let message;
      try {
        message = JSON.parse(event.data);
      } catch {
        return;
      }
      if (message.type !== 'message') return;
      const partner = activePartnerRef.current;
      const belongsToOpenThread =
        partner &&
        (message.senderId === partner.partnerId || message.recipientId === partner.partnerId);
      if (belongsToOpenThread) {
        setMessages((prev) => (prev.some((m) => m.id === message.id) ? prev : [...prev, message]));
      }
      sync();
    };
    const keepAlive = setInterval(() => {
      if (socket.readyState === WebSocket.OPEN) socket.send('ping');
    }, 25000);
    const poll = setInterval(sync, 15000);
    return () => {
      clearInterval(keepAlive);
      clearInterval(poll);
      socket.close();
    };
  }, [loadThread, refreshConversations]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const send = async (event) => {
    event.preventDefault();
    const body = draft.trim();
    if (!body || !activePartner || isSending) return;
    setIsSending(true);
    try {
      const sent = await api(`/chat/${activePartner.partnerId}/messages`, {
        method: 'POST',
        body: { body },
      });
      if (activePartnerRef.current !== activePartner) return;
      setDraft('');
      setMessages((prev) => (prev.some((m) => m.id === sent.id) ? prev : [...prev, sent]));
      refreshConversations();
    } catch (err) {
      setError(err?.message || 'Send failed.');
    } finally {
      setIsSending(false);
    }
  };

  return (
    <>
      <h1 className="page-title">Messages</h1>
      <p className="page-subtitle">Chat with your linked clients — delivered instantly.</p>
      {error ? <ErrorBox>{error}</ErrorBox> : null}

      {notice && <p role="status">{notice}</p>}
      {blocks.length > 0 && (
        <details style={{ marginBottom: 12 }}>
          <summary>Blocked users ({blocks.length})</summary>
          {blocks.map((person) => (
            <button key={person.partnerId} className="btn small" disabled={busy}
              onClick={() => toggleBlock(person, false)}>Unblock {person.partnerName}</button>
          ))}
        </details>
      )}

      <div className={`messages-grid ${activePartner ? 'has-active' : ''}`}>
        <div className="card conversation-list" style={{ padding: 0, overflow: 'hidden' }}>
          {conversations.length === 0 ? (
            <p className="empty">No conversations yet — link a client first.</p>
          ) : (
            conversations.map((conversation) => (
              <button
                type="button"
                key={conversation.partnerId}
                disabled={busy || isSending}
                className="conversation-item"
                onClick={() => openConversation(conversation)}
                aria-current={activePartner?.partnerId === conversation.partnerId ? 'true' : undefined}
                style={{
                  padding: '12px 14px',
                  cursor: 'pointer',
                  borderBottom: '1px solid var(--border)',
                  background:
                    activePartner?.partnerId === conversation.partnerId ? 'var(--surface-alt)' : 'transparent',
                }}
              >
                <div className="row between">
                  <b style={{ textTransform: 'capitalize' }}>{conversation.partnerName}</b>
                  {conversation.unreadCount > 0 ? (
                    <span className="badge danger">{conversation.unreadCount}</span>
                  ) : null}
                </div>
                <div className="muted" style={{ fontSize: 12, marginTop: 3, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                  {conversation.lastMessage || 'No messages yet'}
                </div>
              </button>
            ))
          )}
        </div>

        <div className="card conversation-pane" style={{ display: 'flex', flexDirection: 'column', padding: 0, minWidth: 0 }}>
          {!activePartner ? (
            <p className="empty" style={{ margin: 'auto' }}>
              Select a conversation to start chatting.
            </p>
          ) : (
            <>
              <div style={{ padding: '12px 16px', borderBottom: '1px solid var(--border)', fontWeight: 900, textTransform: 'capitalize' }}>
                <button type="button" className="back-to-list" disabled={busy || isSending} onClick={() => selectPartner(null)}>
                  ‹ All conversations
                </button>
                {activePartner.partnerName}
                <span className="muted" style={{ fontWeight: 700 }}> · {activePartner.partnerRole}</span>
                <button className="btn small danger" style={{ marginLeft: 8 }} disabled={busy || isSending || !!report}
                  onClick={() => toggleBlock(activePartner, true)}>Block user</button>
              </div>
              <div
                className="inset-focus"
                tabIndex={0}
                role="region"
                aria-label={`Messages with ${activePartner.partnerName}`}
                style={{ flex: 1, overflowY: 'auto', padding: 16, display: 'flex', flexDirection: 'column', gap: 8 }}
              >
                {messages.map((message) => {
                  const mine = message.senderId === user?.id;
                  return (
                    <div key={message.id} style={{ display: 'flex', justifyContent: mine ? 'flex-end' : 'flex-start' }}>
                      <div
                        style={{
                          maxWidth: '70%',
                          borderRadius: 12,
                          padding: '8px 13px',
                          background: mine ? 'var(--brand)' : 'var(--surface-alt)',
                          color: mine ? '#04222b' : 'var(--text)',
                          fontWeight: 600,
                          fontSize: 14,
                          lineHeight: 1.5,
                        }}
                      >
                        {message.body}
                        <div style={{ fontSize: 11, color: mine ? '#04222b' : 'var(--text-dim)', textAlign: 'right', marginTop: 3 }}>
                          {formatDateTime(message.createdAt)}
                          {message.senderId === activePartner.partnerId && (
                            <button type="button" className="link-button" disabled={busy || isSending || !!report}
                              style={{ marginLeft: 10, fontSize: 12, color: 'inherit', textDecoration: 'underline' }}
                              onClick={() => setReport(message)}>Report</button>
                          )}
                        </div>
                      </div>
                    </div>
                  );
                })}
                <div ref={bottomRef} />
              </div>
              {report ? (
                <form onSubmit={submitReport} style={{ padding: 12 }}>
                  <p style={{ overflowWrap: 'anywhere' }}>Report to moderators — {report.body.slice(0, 100)}</p>
                  <input className="input" aria-label="Reason for reporting" maxLength={500} required disabled={busy}
                    placeholder="Why are you reporting this message?" value={reason} onChange={(e) => setReason(e.target.value)} />
                  <button className="btn" type="submit" disabled={busy || !reason.trim()}>Send report</button>
                  <button className="btn" type="button" disabled={busy} onClick={() => { setReport(null); setReason(''); }}>Cancel</button>
                </form>
              ) : (
                <form onSubmit={send} style={{ display: 'flex', gap: 8, padding: 12, borderTop: '1px solid var(--border)' }}>
                  <input
                    className="input"
                    aria-label={`Message ${activePartner.partnerName}`}
                    style={{ flex: 1, minWidth: 0 }}
                    value={draft}
                    onChange={(e) => setDraft(e.target.value)}
                    placeholder="Write a message…"
                    maxLength={2000}
                  />
                  <button className="btn" type="submit" disabled={!draft.trim() || isSending}>
                    {isSending ? '…' : 'Send'}
                  </button>
                </form>
              )}
            </>
          )}
        </div>
      </div>
    </>
  );
}
