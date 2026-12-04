'use client';

import { useCallback, useEffect, useState } from 'react';
import { PlanNotice } from '@/components/PlanNotice';
import { api } from '@/lib/api';
import { useAuth } from '@/lib/auth-context';
import { formatDate } from '@/lib/format';
import { isPlanRequired, planForHigherLimit } from '@/lib/plans';
import { ErrorBox } from '@/components/ErrorBox';

const STATUS_TONES = { pending: 'warning', accepted: 'success', revoked: 'danger', expired: 'dim' };

async function copyWithClipboardApi(text) {
  try {
    if (!navigator.clipboard?.writeText) return false;
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}

/** Older browsers and non-secure pages: copy through a hidden, selected text field. */
function copyWithSelection(text) {
  const field = document.createElement('textarea');
  field.value = text;
  field.setAttribute('readonly', '');
  field.style.position = 'fixed';
  field.style.top = '0';
  field.style.left = '0';
  field.style.opacity = '0';
  document.body.appendChild(field);
  field.select();
  let ok = false;
  try {
    ok = document.execCommand('copy');
  } catch {
    ok = false;
  }
  field.remove();
  return ok;
}

export default function InvitesPage() {
  const { entitlements } = useAuth();
  const maxClients = entitlements.limits.maxClients;
  const [invites, setInvites] = useState([]);
  const [clientCount, setClientCount] = useState(null);
  const [planError, setPlanError] = useState(null);
  const [error, setError] = useState(null);
  const [isCreating, setIsCreating] = useState(false);
  const [copiedId, setCopiedId] = useState(null);
  const [copyStatus, setCopyStatus] = useState('');

  const refresh = useCallback(() => {
    api('/trainer/invites')
      .then(setInvites)
      .catch((err) => setError(err?.message || 'Failed to load invites.'));
    api('/trainer/clients')
      .then((rows) => setClientCount(rows.length))
      .catch(() => setClientCount(null));
  }, []);

  const atClientLimit = maxClients != null && clientCount != null && clientCount >= maxClients;

  useEffect(() => {
    refresh();
  }, [refresh]);

  const create = async () => {
    setIsCreating(true);
    setError(null);
    setPlanError(null);
    try {
      await api('/trainer/invites', { method: 'POST', body: {} });
      refresh();
    } catch (err) {
      if (isPlanRequired(err)) {
        setPlanError(err.message);
        refresh();
        return;
      }
      setError(err?.message || 'Could not create an invite.');
    } finally {
      setIsCreating(false);
    }
  };

  const revoke = async (invite) => {
    if (!window.confirm('Revoke this invite code? It will stop working immediately.')) return;
    try {
      await api(`/trainer/invites/${invite.id}`, { method: 'DELETE' });
      refresh();
    } catch (err) {
      setError(err?.message || 'Revoke failed.');
    }
  };

  const copy = async (invite) => {
    setError(null);
    const copied = (await copyWithClipboardApi(invite.token)) || copyWithSelection(invite.token);
    if (!copied) {
      setCopyStatus('');
      setError("Couldn't copy the code. Click the code to select it, then copy it yourself.");
      return;
    }
    setCopiedId(invite.id);
    // Announced by the screen reader through the status region below.
    setCopyStatus('Code copied');
    setTimeout(() => {
      setCopiedId((current) => (current === invite.id ? null : current));
      setCopyStatus('');
    }, 2000);
  };

  return (
    <>
      <div className="row between">
        <div>
          <h1 className="page-title">Client invites</h1>
          <p className="page-subtitle">Codes are single-use and expire after 7 days.</p>
        </div>
        <button className="btn" onClick={create} disabled={isCreating || atClientLimit}>
          {isCreating ? 'Creating…' : '+ New invite code'}
        </button>
      </div>
      {error ? <ErrorBox>{error}</ErrorBox> : null}
      <p className="sr-only" role="status">
        {copyStatus}
      </p>
      {atClientLimit || planError ? (
        <PlanNotice plan={planForHigherLimit(entitlements, 'maxClients')} title="Client limit reached">
          {planError || `Your plan includes ${maxClients} active clients. Your current clients stay.`}
        </PlanNotice>
      ) : null}

      <div className="card" style={{ padding: 0 }} tabIndex={0} role="region" aria-label="Invite codes">
        {invites.length === 0 ? (
          <p className="empty">No invites yet — create a code and send it to your client.</p>
        ) : (
          <table>
            <thead>
              <tr>
                <th>Code</th>
                <th>Status</th>
                <th>Expires</th>
                <th>For</th>
                <th>
                  <span className="sr-only">Actions</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {invites.map((invite) => (
                <tr key={invite.id}>
                  <td>
                    <span className="invite-code">{invite.token}</span>
                  </td>
                  <td>
                    <span className={`badge ${STATUS_TONES[invite.status] ?? 'dim'}`}>{invite.status}</span>
                  </td>
                  <td className="muted nowrap">{formatDate(invite.expiresAt)}</td>
                  <td className="muted">{invite.email || 'anyone'}</td>
                  <td style={{ textAlign: 'right' }}>
                    {invite.status === 'pending' ? (
                      <span className="row" style={{ justifyContent: 'flex-end' }}>
                        <button
                          type="button"
                          className="btn secondary small"
                          aria-label={`Copy code ${invite.token}`}
                          onClick={() => copy(invite)}
                        >
                          {copiedId === invite.id ? 'Copied' : 'Copy'}
                        </button>
                        <button type="button" className="btn danger small" onClick={() => revoke(invite)}>
                          Revoke
                        </button>
                      </span>
                    ) : null}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </>
  );
}
