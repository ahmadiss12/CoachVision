'use client';

import Link from 'next/link';
import { useCallback, useEffect, useRef, useState } from 'react';
import { api } from '@/lib/api';
import { useAuth } from '@/lib/auth-context';
import { ErrorBox } from '@/components/ErrorBox';
import { PlanNotice, PlanTag } from '@/components/PlanNotice';
import { formatDate, formatDay, plural, toDate } from '@/lib/format';
import { hasFeature, planForFeature, planForHigherLimit } from '@/lib/plans';

const LIVE_POLL_MS = 5000;

/** True when the server sends the activity fields (lastWorkoutAt, workoutsLast7Days, avgFormScore7d). */
function hasActivity(client) {
  return client && 'lastWorkoutAt' in client && 'workoutsLast7Days' in client;
}

/** Clients with no workout in 7 days first, then the longest since their last workout. */
function sortByNeed(clients) {
  if (!clients.every(hasActivity)) return clients; // Older server: keep its order.
  const since = (c) => toDate(c.lastWorkoutAt)?.getTime() ?? -Infinity;
  return [...clients].sort((a, b) => {
    const idleA = Number(a.workoutsLast7Days) === 0 ? 0 : 1;
    const idleB = Number(b.workoutsLast7Days) === 0 ? 0 : 1;
    if (idleA !== idleB) return idleA - idleB;
    const diff = since(a) - since(b);
    if (diff !== 0) return diff;
    return a.displayName.localeCompare(b.displayName);
  });
}

function scoreTone(score) {
  return score >= 80 ? 'success' : score >= 60 ? 'warning' : 'danger';
}

function liveHref(client, live) {
  const params = new URLSearchParams({ client: client.displayName, exercise: live.exerciseId });
  return `/live/${live.sessionId}?${params}`;
}

export default function ClientsPage() {
  const { entitlements } = useAuth();
  const canWatchLive = hasFeature(entitlements, 'live_monitoring');
  const livePlan = planForFeature(entitlements, 'live_monitoring');
  const maxClients = entitlements.limits.maxClients;
  const [clients, setClients] = useState([]);
  const [liveSessions, setLiveSessions] = useState([]);
  const [error, setError] = useState(null);
  const [isLoading, setIsLoading] = useState(true);
  const liveIdsRef = useRef(new Set());

  const loadClients = useCallback(() => {
    return api('/trainer/clients')
      .then((rows) => {
        setClients(rows);
        setError(null);
      })
      .catch((err) => setError(err?.message || "Couldn't load your clients."))
      .finally(() => setIsLoading(false));
  }, []);

  useEffect(() => {
    loadClients();
  }, [loadClients]);

  // Poll for live workouts so "Training now" appears within seconds. When a
  // workout ends, reload the list so its last workout and counts are current.
  // Plans without live monitoring always get an empty list, so they skip the poll.
  useEffect(() => {
    if (!canWatchLive) {
      setLiveSessions([]);
      liveIdsRef.current = new Set();
      return undefined;
    }
    let cancelled = false;
    const poll = () =>
      api('/trainer/clients/live')
        .then((rows) => {
          if (cancelled) return;
          const ids = new Set(rows.map((row) => String(row.clientId)));
          const someoneFinished = [...liveIdsRef.current].some((id) => !ids.has(id));
          liveIdsRef.current = ids;
          setLiveSessions(rows);
          if (someoneFinished) loadClients();
        })
        .catch(() => undefined);
    poll();
    const interval = setInterval(poll, LIVE_POLL_MS);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, [canWatchLive, loadClients]);

  const liveByClient = new Map(liveSessions.map((row) => [String(row.clientId), row]));
  const rows = sortByNeed(clients);
  const knowsActivity = clients.length > 0 && clients.every(hasActivity);
  const idleCount = knowsActivity ? clients.filter((c) => Number(c.workoutsLast7Days) === 0).length : null;
  const trainingNow = clients.filter((c) => liveByClient.has(String(c.clientId))).length;

  const subtitle = [
    maxClients == null ? plural(clients.length, 'client') : `${clients.length} of ${maxClients} clients`,
    canWatchLive ? `${trainingNow} training now` : null,
    idleCount != null ? `${idleCount} with no workout in the last 7 days` : null,
  ]
    .filter(Boolean)
    .join(' · ');

  return (
    <>
      <div className="row between">
        <h1 className="page-title">My clients</h1>
        {livePlan && canWatchLive && entitlements.earlyAccess ? (
          <PlanTag plan={livePlan} note="live view free in early access" />
        ) : null}
      </div>
      <p className="page-subtitle">{isLoading ? 'Loading…' : subtitle}</p>
      {error ? <ErrorBox>{error}</ErrorBox> : null}
      {maxClients != null && !isLoading && clients.length >= maxClients ? (
        <PlanNotice plan={planForHigherLimit(entitlements, 'maxClients')} title="Client limit reached">
          Your current clients stay. Upgrade to coach more.
        </PlanNotice>
      ) : null}
      {!canWatchLive && clients.length > 0 ? (
        <PlanNotice plan={livePlan}>Watch your clients&apos; workouts live, rep by rep.</PlanNotice>
      ) : null}
      <div className="card" style={{ padding: 0 }} tabIndex={0} role="region" aria-label="Clients">
        {isLoading ? (
          <p className="empty">Loading…</p>
        ) : clients.length === 0 ? (
          <p className="empty">
            No clients yet.
            <br />
            Create an invite code on the Invites page and share it with your client.
          </p>
        ) : (
          <table>
            <thead>
              <tr>
                <th scope="col">Client</th>
                <th scope="col">Last workout</th>
                <th scope="col">Last 7 days</th>
                <th scope="col">Avg score</th>
                <th scope="col">Client since</th>
                <th scope="col">
                  <span className="sr-only">Actions</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {rows.map((client) => {
                const live = liveByClient.get(String(client.clientId));
                return (
                  <tr key={client.clientId}>
                    <td>
                      <div className="row nowrap" style={{ gap: 8 }}>
                        <Link
                          href={`/clients/${client.clientId}`}
                          className="client-link"
                          style={{ textTransform: 'capitalize' }}
                        >
                          {client.displayName}
                        </Link>
                        {live ? <span className="badge danger">Training now</span> : null}
                      </div>
                      <div className="muted" style={{ fontSize: 12, marginTop: 2 }}>
                        {client.email}
                      </div>
                    </td>
                    <td className="nowrap">
                      {!hasActivity(client)
                        ? '—'
                        : client.lastWorkoutAt
                          ? formatDay(client.lastWorkoutAt)
                          : <span className="muted">No workouts yet</span>}
                    </td>
                    <td className="nowrap">
                      {!hasActivity(client) ? (
                        '—'
                      ) : Number(client.workoutsLast7Days) === 0 ? (
                        <span className="text-warning">{plural(0, 'workout')}</span>
                      ) : (
                        plural(client.workoutsLast7Days, 'workout')
                      )}
                    </td>
                    <td>
                      {client.avgFormScore7d != null && Number(client.avgFormScore7d) > 0 ? (
                        <span className={`badge ${scoreTone(Number(client.avgFormScore7d))}`}>
                          {Math.round(Number(client.avgFormScore7d))}
                        </span>
                      ) : (
                        '—'
                      )}
                    </td>
                    <td className="muted nowrap">{formatDate(client.linkedAt)}</td>
                    <td className="nowrap" style={{ textAlign: 'right' }}>
                      {live ? (
                        <Link href={liveHref(client, live)} className="btn small">
                          Watch live
                        </Link>
                      ) : null}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
    </>
  );
}
