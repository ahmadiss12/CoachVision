'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { api } from '@/lib/api';
import { useAuth } from '@/lib/auth-context';
import { ErrorBox } from '@/components/ErrorBox';
import { PlanNotice } from '@/components/PlanNotice';
import { EXERCISE_CATALOG, exerciseLabel, exerciseMeta, isHold } from '@/lib/exercises';
import { formatDuration, plural } from '@/lib/format';
import {
  canUseExercise,
  hasFeature,
  isPlanRequired,
  planForExercise,
  planForHigherLimit,
  planLabel,
} from '@/lib/plans';

const WEEKDAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];
const WEEKDAY_SHORT = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
const MAX_WEEKS = 4;

// dayIndex 1 = Monday of week 1 ... 7 = Sunday, 8 = Monday of week 2, up to weeks * 7.
const weekOf = (dayIndex) => Math.ceil(dayIndex / 7);
const weekdayOf = (dayIndex) => (dayIndex - 1) % 7;

/** "Monday" in a 1-week program, "Week 2 · Monday" otherwise. */
function dayLabel(dayIndex, weeks) {
  const weekday = WEEKDAYS[weekdayOf(dayIndex)];
  return weeks > 1 ? `Week ${weekOf(dayIndex)} · ${weekday}` : weekday;
}

/** "Monday, Tuesday and Week 2 · Friday". */
function listOf(items) {
  if (items.length <= 1) return items.join('');
  return `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`;
}

function targetText(exercise) {
  const amount = isHold(exercise.exerciseId) ? formatDuration(exercise.targetReps) : exercise.targetReps;
  return `${exercise.targetSets}×${amount}`;
}

export default function ProgramsPage() {
  const { entitlements } = useAuth();
  const maxPrograms = entitlements.limits.maxPrograms;
  const [programs, setPrograms] = useState([]);
  const [isLoaded, setIsLoaded] = useState(false);
  const [clients, setClients] = useState([]);
  const [error, setError] = useState(null);
  const [status, setStatus] = useState('');
  // null: closed, 'new': creating, or the program being edited.
  const [builderFor, setBuilderFor] = useState(null);
  const [assigningProgram, setAssigningProgram] = useState(null);

  const refresh = useCallback(() => {
    api('/trainer/programs')
      .then((rows) => {
        setPrograms(rows);
        setIsLoaded(true);
      })
      .catch((err) => setError(err?.message || "Couldn't load your programs."));
    api('/trainer/clients')
      .then(setClients)
      .catch(() => setClients([]));
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  // Only once the list has loaded, so the button does not flash away. Editing
  // an existing program never counts against the limit.
  const atProgramLimit = maxPrograms != null && isLoaded && programs.length >= maxPrograms;

  const remove = async (program) => {
    if (!window.confirm(`Delete "${program.name}"? Clients assigned to it will lose their plan.`)) return;
    setError(null);
    try {
      await api(`/trainer/programs/${program.id}`, { method: 'DELETE' });
      setStatus(`Deleted "${program.name}".`);
      refresh();
    } catch (err) {
      setError(err?.message || "Couldn't delete the program.");
    }
  };

  const openBuilder = (target) => {
    setStatus('');
    setError(null);
    setAssigningProgram(null);
    setBuilderFor(target);
  };

  return (
    <>
      <div className="row between">
        <div>
          <h1 className="page-title">Programs</h1>
          <p className="page-subtitle">Build training plans and assign them to clients.</p>
        </div>
        <button
          type="button"
          className="btn"
          aria-expanded={builderFor === 'new'}
          onClick={() => openBuilder(builderFor === 'new' ? null : 'new')}
          disabled={atProgramLimit && builderFor !== 'new'}
        >
          {builderFor === 'new' ? 'Close builder' : '+ New program'}
        </button>
      </div>
      {error ? <ErrorBox>{error}</ErrorBox> : null}
      <p className="status-line" role="status">
        {status}
      </p>
      {atProgramLimit && builderFor !== 'new' ? (
        <PlanNotice
          plan={planForHigherLimit(entitlements, 'maxPrograms')}
          title={`Your plan includes ${plural(maxPrograms, 'program')}`}
        >
          Your existing programs stay and you can still edit them. Upgrade to build more.
        </PlanNotice>
      ) : null}

      {builderFor === 'new' ? (
        <ProgramBuilder
          key="new"
          entitlements={entitlements}
          onCancel={() => setBuilderFor(null)}
          onSaved={(saved) => {
            setBuilderFor(null);
            setStatus(`Created "${saved.name}".`);
            refresh();
          }}
        />
      ) : null}

      <div className="grid" style={{ marginTop: 14 }}>
        {programs.length === 0 ? (
          <div className="card">
            <p className="empty">No programs yet. Create your first one.</p>
          </div>
        ) : (
          programs.map((program) =>
            builderFor && builderFor !== 'new' && builderFor.id === program.id ? (
              <ProgramBuilder
                key={`edit-${program.id}`}
                program={program}
                entitlements={entitlements}
                onCancel={() => setBuilderFor(null)}
                onSaved={(saved) => {
                  setBuilderFor(null);
                  setStatus(`Saved changes to "${saved.name}".`);
                  refresh();
                }}
              />
            ) : (
              <ProgramCard
                key={program.id}
                program={program}
                clients={clients}
                isAssigning={assigningProgram === program.id}
                onEdit={() => openBuilder(program)}
                onDelete={() => remove(program)}
                onToggleAssign={() => setAssigningProgram(assigningProgram === program.id ? null : program.id)}
                onAssigned={(client) => {
                  setAssigningProgram(null);
                  setStatus(`Assigned "${program.name}" to ${client.displayName}. The plan starts on the Monday of this week.`);
                  refresh();
                }}
              />
            ),
          )
        )}
      </div>
    </>
  );
}

function ProgramCard({ program, clients, isAssigning, onEdit, onDelete, onToggleAssign, onAssigned }) {
  const days = [...program.days].sort((a, b) => a.dayIndex - b.dayIndex);
  const exerciseCount = days.reduce((sum, d) => sum + d.exercises.length, 0);
  return (
    <div className="card">
      <div className="row between">
        <div>
          <h2 className="section-title" style={{ marginBottom: 2 }}>
            {program.name}
          </h2>
          <span className="muted">
            {plural(program.weeks, 'week')} · {plural(days.length, 'training day')} · {plural(exerciseCount, 'exercise')}
          </span>
        </div>
        <div className="row" style={{ flexWrap: 'wrap' }}>
          <button type="button" className="btn secondary small" aria-expanded={isAssigning} onClick={onToggleAssign}>
            Assign
          </button>
          <button type="button" className="btn secondary small" onClick={onEdit}>
            Edit
          </button>
          <button type="button" className="btn danger small" onClick={onDelete}>
            Delete
          </button>
        </div>
      </div>

      <ul className="day-list">
        {days.map((day) => (
          <li key={day.id ?? day.dayIndex}>
            <b>{dayLabel(day.dayIndex, program.weeks)}:</b>{' '}
            {day.exercises.map((e) => `${exerciseLabel(e.exerciseId)} ${targetText(e)}`).join(', ')}
          </li>
        ))}
      </ul>

      {isAssigning ? <AssignPicker program={program} clients={clients} onAssigned={onAssigned} /> : null}
    </div>
  );
}

function AssignPicker({ program, clients, onAssigned }) {
  const [busyId, setBusyId] = useState(null);
  const [error, setError] = useState(null);

  const assign = async (client) => {
    setBusyId(client.clientId);
    setError(null);
    try {
      // No startDate: the plan starts on the Monday of the client's current week.
      await api(`/trainer/programs/${program.id}/assign`, {
        method: 'POST',
        body: { clientId: client.clientId },
      });
      onAssigned(client);
    } catch (err) {
      setError(err?.message || "Couldn't assign the program.");
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div style={{ marginTop: 12, borderTop: '1px solid var(--border)', paddingTop: 12 }}>
      {error ? <ErrorBox>{error}</ErrorBox> : null}
      {clients.length === 0 ? (
        <p className="muted">No active clients yet. Invite one first.</p>
      ) : (
        <>
          <p className="muted" style={{ marginBottom: 8 }}>
            Assign to a client. The plan starts on the Monday of this week.
          </p>
          <div className="row" style={{ flexWrap: 'wrap', gap: 8 }}>
            {clients.map((client) => (
              <button
                type="button"
                key={client.clientId}
                className="btn secondary small"
                disabled={busyId !== null}
                onClick={() => assign(client)}
                style={{ textTransform: 'capitalize' }}
              >
                {busyId === client.clientId ? 'Assigning…' : client.displayName}
              </button>
            ))}
          </div>
        </>
      )}
    </div>
  );
}

/** Builder state from a saved program, keeping the notes the builder does not show. */
function daysFromProgram(program) {
  return [...program.days]
    .sort((a, b) => a.dayIndex - b.dayIndex)
    .map((day) => ({
      dayIndex: day.dayIndex,
      notes: day.notes ?? null,
      exercises: [...day.exercises]
        .sort((a, b) => (a.position ?? 0) - (b.position ?? 0))
        .map((e) => ({
          exerciseId: e.exerciseId,
          targetSets: e.targetSets,
          targetReps: e.targetReps,
          restSeconds: e.restSeconds,
          externalLoadKg: e.externalLoadKg ?? 0,
          notes: e.notes ?? null,
        })),
    }));
}

function ProgramBuilder({ program = null, entitlements, onSaved, onCancel }) {
  const isEdit = Boolean(program);
  // A program can only prescribe what the trainer's own plan covers.
  const canPrescribeLoad = hasFeature(entitlements, 'weighted_training');
  const [planError, setPlanError] = useState(null);
  const [name, setName] = useState(program?.name ?? '');
  const [weeks, setWeeks] = useState(program?.weeks ?? 1);
  const [days, setDays] = useState(() => (program ? daysFromProgram(program) : [{ dayIndex: 1, notes: null, exercises: [] }]));
  const [error, setError] = useState(null);
  const [isSaving, setIsSaving] = useState(false);
  const nameRef = useRef(null);
  const idPrefix = isEdit ? `edit-${program.id}` : 'new';

  useEffect(() => {
    nameRef.current?.focus();
  }, []);

  const sortedDays = [...days].sort((a, b) => a.dayIndex - b.dayIndex);

  const toggleDay = (dayIndex) => {
    const existing = days.find((d) => d.dayIndex === dayIndex);
    if (existing) {
      if (
        existing.exercises.length > 0 &&
        !window.confirm(`Turn off ${dayLabel(dayIndex, weeks)}? Its ${plural(existing.exercises.length, 'exercise')} will be removed.`)
      ) {
        return;
      }
      setDays((prev) => prev.filter((d) => d.dayIndex !== dayIndex));
    } else {
      setDays((prev) => [...prev, { dayIndex, notes: null, exercises: [] }]);
    }
  };

  const changeWeeks = (nextWeeks) => {
    const dropped = days.filter((d) => d.dayIndex > nextWeeks * 7);
    if (dropped.length) {
      const names = listOf(dropped.sort((a, b) => a.dayIndex - b.dayIndex).map((d) => dayLabel(d.dayIndex, weeks)));
      const ok = window.confirm(
        `A ${plural(nextWeeks, 'week')} program has no room for ${names}. Remove ${dropped.length === 1 ? 'that day' : 'those days'}?`,
      );
      if (!ok) return;
      setDays((prev) => prev.filter((d) => d.dayIndex <= nextWeeks * 7));
    }
    setWeeks(nextWeeks);
  };

  const updateDay = (dayIndex, update) => {
    setDays((prev) => prev.map((d) => (d.dayIndex === dayIndex ? update(d) : d)));
  };

  const patchExercise = (dayIndex, position, patch) => {
    updateDay(dayIndex, (d) => ({ ...d, exercises: d.exercises.map((e, i) => (i === position ? { ...e, ...patch } : e)) }));
  };

  const save = async (event) => {
    event.preventDefault();
    setError(null);
    setPlanError(null);
    if (!name.trim()) {
      setError('Give the program a name.');
      nameRef.current?.focus();
      return;
    }
    if (!sortedDays.length) {
      setError('Pick at least one training day.');
      return;
    }
    const empty = sortedDays.filter((d) => d.exercises.length === 0);
    if (empty.length) {
      const names = listOf(empty.map((d) => dayLabel(d.dayIndex, weeks)));
      setError(`Add an exercise to ${names}, or turn ${empty.length === 1 ? 'that day' : 'those days'} off.`);
      return;
    }
    const body = {
      name: name.trim(),
      // The builder does not edit the description or notes; send them back unchanged.
      description: program?.description ?? null,
      weeks,
      days: sortedDays.map((d) => ({
        dayIndex: d.dayIndex,
        notes: d.notes ?? null,
        exercises: d.exercises.map((e) => ({
          exerciseId: e.exerciseId,
          targetSets: e.targetSets,
          targetReps: e.targetReps,
          restSeconds: e.restSeconds,
          externalLoadKg:
            canPrescribeLoad && e.externalLoadKg > 0 && exerciseMeta(e.exerciseId)?.load ? e.externalLoadKg : null,
          notes: e.notes ?? null,
        })),
      })),
    };
    setIsSaving(true);
    try {
      const saved = isEdit
        ? await api(`/trainer/programs/${program.id}`, { method: 'PUT', body })
        : await api('/trainer/programs', { method: 'POST', body });
      onSaved(saved || body);
    } catch (err) {
      if (isPlanRequired(err)) {
        setPlanError(err.message);
      } else {
        setError(err?.message || "Couldn't save the program.");
      }
      setIsSaving(false);
    }
  };

  return (
    <form
      className="card"
      onSubmit={save}
      aria-label={isEdit ? `Edit ${program.name}` : 'New program'}
      style={{ marginTop: isEdit ? 0 : 14, display: 'grid', gap: 14 }}
    >
      <h2 className="section-title" style={{ marginBottom: 0 }}>
        {isEdit ? `Edit ${program.name}` : 'New program'}
      </h2>
      {error ? <ErrorBox style={{ marginBottom: 0 }}>{error}</ErrorBox> : null}
      {planError ? (
        <div role="alert">
          <PlanNotice title="Not included in your plan">{planError}</PlanNotice>
        </div>
      ) : null}
      <div className="grid cols-2">
        <div>
          <label className="field" htmlFor={`${idPrefix}-name`}>
            Program name
          </label>
          <input
            id={`${idPrefix}-name`}
            ref={nameRef}
            className="input"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="e.g. Beginner full body"
            maxLength={120}
          />
        </div>
        <div>
          <label className="field" htmlFor={`${idPrefix}-weeks`}>
            Cycle length
          </label>
          <select
            id={`${idPrefix}-weeks`}
            className="select"
            value={weeks}
            onChange={(e) => changeWeeks(Number(e.target.value))}
          >
            {Array.from({ length: MAX_WEEKS }, (_, i) => i + 1).map((w) => (
              <option key={w} value={w}>
                {plural(w, 'week')}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div style={{ display: 'grid', gap: 10 }}>
        <span className="field" style={{ marginBottom: 0 }}>
          Training days
        </span>
        {Array.from({ length: weeks }, (_, w) => w + 1).map((week) => (
          <div
            key={week}
            role="group"
            aria-label={weeks > 1 ? `Training days in week ${week}` : 'Training days'}
            className="week-row"
          >
            {weeks > 1 ? <span className="muted week-name">Week {week}</span> : null}
            <div className="day-toggles">
              {WEEKDAY_SHORT.map((short, i) => {
                const dayIndex = (week - 1) * 7 + i + 1;
                const on = days.some((d) => d.dayIndex === dayIndex);
                return (
                  <button
                    type="button"
                    key={dayIndex}
                    className="day-toggle"
                    aria-pressed={on}
                    // The name keeps the visible "Mon" (label in name); the week comes from the group too.
                    aria-label={weeks > 1 ? `Week ${week} · ${short}` : short}
                    title={dayLabel(dayIndex, weeks)}
                    onClick={() => toggleDay(dayIndex)}
                  >
                    {short}
                  </button>
                );
              })}
            </div>
          </div>
        ))}
      </div>

      {sortedDays.map((day) => {
        const label = dayLabel(day.dayIndex, weeks);
        return (
          <fieldset key={day.dayIndex} className="day-box">
            <legend>{label}</legend>
            {day.exercises.length === 0 ? <p className="muted">No exercises yet.</p> : null}
            {day.exercises.map((exercise, position) => {
              const meta = exerciseMeta(exercise.exerciseId);
              const exLabel = exerciseLabel(exercise.exerciseId);
              return (
                <div key={position} className="row" style={{ flexWrap: 'wrap', gap: 8, marginBottom: 8 }}>
                  <span className="badge brand" style={{ minWidth: 110, justifyContent: 'center' }}>
                    {exLabel}
                  </span>
                  <NumberField label="sets" a11yLabel={`${exLabel} sets`} value={exercise.targetSets} min={1} max={20} onChange={(v) => patchExercise(day.dayIndex, position, { targetSets: v })} />
                  <NumberField label={meta?.hold ? 'sec' : 'reps'} a11yLabel={`${exLabel} ${meta?.hold ? 'seconds' : 'reps'}`} value={exercise.targetReps} min={1} max={500} onChange={(v) => patchExercise(day.dayIndex, position, { targetReps: v })} />
                  <NumberField label="rest s" a11yLabel={`${exLabel} rest seconds`} value={exercise.restSeconds} min={0} max={600} onChange={(v) => patchExercise(day.dayIndex, position, { restSeconds: v })} />
                  {meta?.load && canPrescribeLoad ? (
                    <NumberField label="kg" a11yLabel={`${exLabel} added weight in kg`} value={exercise.externalLoadKg} min={0} max={300} step="any" onChange={(v) => patchExercise(day.dayIndex, position, { externalLoadKg: v })} />
                  ) : null}
                  <button
                    type="button"
                    className="btn danger small"
                    aria-label={`Remove ${exLabel} from ${label}`}
                    onClick={() =>
                      updateDay(day.dayIndex, (d) => ({ ...d, exercises: d.exercises.filter((_, i) => i !== position) }))
                    }
                  >
                    Remove
                  </button>
                </div>
              );
            })}

            <select
              className="select"
              style={{ maxWidth: 260 }}
              aria-label={`Add an exercise to ${label}`}
              value=""
              onChange={(e) => {
                const exerciseId = e.target.value;
                if (!exerciseId) return;
                updateDay(day.dayIndex, (d) => ({
                  ...d,
                  exercises: [
                    ...d.exercises,
                    {
                      exerciseId,
                      targetSets: 3,
                      targetReps: isHold(exerciseId) ? 30 : 10,
                      restSeconds: 60,
                      externalLoadKg: 0,
                      notes: null,
                    },
                  ],
                }));
              }}
            >
              <option value="">+ Add exercise…</option>
              {EXERCISE_CATALOG.map((entry) => {
                const isLocked = !canUseExercise(entitlements, entry.id);
                const text = entry.hold ? `${entry.label} (seconds)` : entry.label;
                return (
                  <option key={entry.id} value={entry.id} disabled={isLocked}>
                    {isLocked ? `🔒 ${text} (${planLabel(planForExercise(entitlements, entry.id))})` : text}
                  </option>
                );
              })}
            </select>
          </fieldset>
        );
      })}

      <div className="row" style={{ flexWrap: 'wrap' }}>
        <button type="submit" className="btn" disabled={isSaving}>
          {isSaving ? 'Saving…' : isEdit ? 'Save changes' : 'Save program'}
        </button>
        <button type="button" className="btn secondary" onClick={onCancel}>
          Cancel
        </button>
      </div>
    </form>
  );
}

function NumberField({ label, a11yLabel, value, min, max, step = 1, onChange }) {
  // The text while someone types, so the field can be cleared and typed again.
  const [text, setText] = useState(null);
  return (
    <label className="row" style={{ gap: 5 }}>
      <span className="muted" style={{ fontSize: 11, fontWeight: 800, textTransform: 'uppercase' }} aria-hidden="true">
        {label}
      </span>
      <input
        className="input"
        type="number"
        aria-label={a11yLabel}
        style={{ width: 74 }}
        value={text ?? value}
        min={min}
        max={max}
        step={step}
        onChange={(e) => {
          setText(e.target.value);
          if (e.target.value !== '') onChange(Math.max(min, Math.min(max, Number(e.target.value) || 0)));
        }}
        onBlur={() => setText(null)}
      />
    </label>
  );
}
