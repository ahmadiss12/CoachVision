'use client';

import { useCallback, useEffect, useMemo, useState } from 'react';
import { api } from '@/lib/api';
import { useAuth } from '@/lib/auth-context';
import { ErrorBox } from '@/components/ErrorBox';
import { formatDate, formatDateTime } from '@/lib/format';

const ROLE_TONES = { client: 'brand', trainer: 'success', admin: 'warning' };
const PLANS = ['free', 'plus', 'pro'];

export default function AdminPage() {
  const { user: me } = useAuth();
  const [stats, setStats] = useState(null);
  const [users, setUsers] = useState([]);
  const [query, setQuery] = useState('');
  const [error, setError] = useState(null);

  const [reports, setReports] = useState(null);
  const [reviewing, setReviewing] = useState(false);

  const loadReports = async () => {
    setReviewing(true);
    setError(null);
    try {
      const rows = await api('/admin/chat/reports');
      setReports(rows.filter((row) => row.status === 'pending'));
    } catch (err) {
      setError(err.message || 'Could not load reports.');
    } finally {
      setReviewing(false);
    }
  };

  const review = async (report, action, label) => {
    if (!window.confirm(action === 'ban' ? 'Remove the message and disable chat for this sender?' : `${label}?`)) return;
    setReviewing(true);
    try {
      await api(`/admin/chat/reports/${report.id}`, { method: 'PATCH', body: { action } });
      setReports((rows) => rows.filter((row) => row.id !== report.id));
      await loadReports();
    } catch (err) {
      setError(err.message || 'Moderation failed.');
      setReviewing(false);
    }
  };

  const refresh = useCallback(() => {
    api('/admin/stats')
      .then(setStats)
      .catch(() => setStats(null));
    api('/admin/users')
      .then(setUsers)
      .catch((err) => setError(err?.message || 'Failed to load users.'));
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const visible = useMemo(() => {
    const needle = query.trim().toLowerCase();
    if (!needle) return users;
    return users.filter(
      (u) =>
        u.email.toLowerCase().includes(needle) ||
        u.displayName.toLowerCase().includes(needle) ||
        u.role.includes(needle),
    );
  }, [users, query]);

  const changeRole = async (target, role) => {
    setError(null);
    try {
      const updated = await api(`/admin/users/${target.id}/role`, { method: 'PATCH', body: { role } });
      setUsers((prev) => prev.map((u) => (u.id === updated.id ? updated : u)));
      api('/admin/stats').then(setStats).catch(() => undefined);
    } catch (err) {
      setError(err?.message || 'Role change failed.');
    }
  };

  // Sets a plan by hand, for testing and gifted plans until billing exists.
  const changePlan = async (target, plan) => {
    setError(null);
    try {
      const updated = await api(`/admin/users/${target.id}/plan`, { method: 'PATCH', body: { plan } });
      setUsers((prev) => prev.map((u) => (u.id === updated.id ? updated : u)));
    } catch (err) {
      setError(err?.message || 'Plan change failed.');
    }
  };

  // Older servers do not send a plan; the column is hidden rather than wrong.
  const showsPlans = users.some((u) => u.subscriptionPlan !== undefined);

  const removeUser = async (target) => {
    if (
      !window.confirm(
        `Delete ${target.displayName} (${target.email})?\n\nThis permanently removes the account and ALL its data. This cannot be undone.`,
      )
    )
      return;
    setError(null);
    try {
      await api(`/admin/users/${target.id}`, { method: 'DELETE' });
      setUsers((prev) => prev.filter((u) => u.id !== target.id));
      api('/admin/stats').then(setStats).catch(() => undefined);
    } catch (err) {
      setError(err?.message || 'Delete failed.');
    }
  };

  return (
    <>
      <h1 className="page-title">Admin</h1>
      <p className="page-subtitle">Platform overview and user management.</p>
      {error ? <ErrorBox>{error}</ErrorBox> : null}

      <section className="card" style={{ marginBottom: 14, overflowWrap: 'anywhere' }}>
        <div className="row between">
          <h2>Chat reports</h2>
          <div className="row">
            <button className="btn small" disabled={reviewing} onClick={loadReports}>
              {reports ? 'Refresh' : 'Review reports'}
            </button>
            {reports && <button className="btn secondary small" disabled={reviewing} onClick={() => setReports(null)}>Hide</button>}
          </div>
        </div>
        {reports?.length === 0 && <p role="status">No pending reports.</p>}
        {reports?.map((report) => (
          <article key={report.id} style={{ borderTop: '1px solid var(--border)', marginTop: 12, paddingTop: 12, display: 'grid', gap: 8 }}>
            <p className="muted">{formatDateTime(report.createdAt)} · From {users.find((u) => u.id === report.senderId)?.email || report.senderId}</p>
            <blockquote>{report.body}</blockquote>
            <p>Reason — {report.reason}</p>
            <div className="row" style={{ flexWrap: 'wrap' }}>
              {[['dismiss', 'Dismiss report'], ['remove', 'Remove message'], ['ban', 'Ban sender from chat']].map(([action, label]) => (
                <button key={action} className={action === 'ban' ? 'btn small danger' : 'btn small'}
                  disabled={reviewing} onClick={() => review(report, action, label)}>{label}</button>
              ))}
            </div>
          </article>
        ))}
      </section>

      {stats ? (
        <div className="grid cols-4" style={{ marginBottom: 14 }}>
          <div className="stat-card">
            <div className="value">{stats.totalUsers}</div>
            <div className="label">Users</div>
          </div>
          <div className="stat-card">
            <div className="value">
              {stats.clients} / {stats.trainers}
            </div>
            <div className="label">Clients / trainers</div>
          </div>
          <div className="stat-card">
            <div className="value">{stats.completedSessions}</div>
            <div className="label">Workouts (all time)</div>
          </div>
          <div className="stat-card">
            <div className="value">{stats.sessionsLast7d}</div>
            <div className="label">Workouts (7 days)</div>
          </div>
        </div>
      ) : null}

      {stats ? (
        <div className="grid cols-2" style={{ marginBottom: 14 }}>
          <div className="stat-card">
            <div className="value">{stats.activeCoachingLinks}</div>
            <div className="label">Active coaching links</div>
          </div>
          <div className="stat-card">
            <div className="value">{stats.pendingInvites}</div>
            <div className="label">Pending invites</div>
          </div>
        </div>
      ) : null}

      <div className="card" style={{ padding: 0 }} tabIndex={0} role="region" aria-label="Users">
        <div style={{ padding: 14, borderBottom: '1px solid var(--border)' }}>
          <input
            className="input"
            type="search"
            aria-label="Search users"
            placeholder="Search by name, email, or role…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>
        <table>
          <thead>
            <tr>
              <th scope="col">User</th>
              <th scope="col">Email</th>
              <th scope="col">Joined</th>
              <th scope="col">Role</th>
              {showsPlans ? <th scope="col">Plan</th> : null}
              <th scope="col">
                <span className="sr-only">Actions</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {visible.map((u) => (
              <tr key={u.id}>
                <td style={{ fontWeight: 800, textTransform: 'capitalize' }}>
                  {u.displayName}
                  {me?.id === u.id ? <span className="muted"> (you)</span> : null}
                </td>
                <td className="muted">{u.email}</td>
                <td className="muted">{formatDate(u.createdAt)}</td>
                <td>
                  {me?.id === u.id ? (
                    <span className={`badge ${ROLE_TONES[u.role]}`}>{u.role}</span>
                  ) : (
                    <select
                      aria-label={`Role for ${u.displayName}`}
                      className="select"
                      style={{ width: 120, padding: '5px 8px', fontSize: 13 }}
                      value={u.role}
                      onChange={(e) => changeRole(u, e.target.value)}
                    >
                      <option value="client">client</option>
                      <option value="trainer">trainer</option>
                      <option value="admin">admin</option>
                    </select>
                  )}
                </td>
                {showsPlans ? (
                  <td>
                    <select
                      aria-label={`Plan for ${u.displayName}`}
                      className="select"
                      style={{ width: 100, padding: '5px 8px', fontSize: 13 }}
                      value={u.subscriptionPlan ?? 'free'}
                      onChange={(e) => changePlan(u, e.target.value)}
                    >
                      {PLANS.map((plan) => (
                        <option key={plan} value={plan}>
                          {plan}
                        </option>
                      ))}
                    </select>
                  </td>
                ) : null}
                <td style={{ textAlign: 'right' }}>
                  {me?.id !== u.id ? (
                    <button className="btn danger small" onClick={() => removeUser(u)}>
                      Delete
                    </button>
                  ) : null}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
