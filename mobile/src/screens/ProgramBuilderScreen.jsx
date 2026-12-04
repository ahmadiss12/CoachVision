import { Ionicons } from '@expo/vector-icons';
import { useLocalSearchParams, useRouter } from 'expo-router';
import React, { useEffect, useRef, useState } from 'react';
import {
    AccessibilityInfo,
    findNodeHandle,
    Platform,
    Pressable,
    ScrollView,
    StyleSheet,
    Text,
    View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Card } from '@/src/components/Card';
import { Input } from '@/src/components/Input';
import { LockedNotice } from '@/src/components/LockedNotice';
import { PrimaryButton } from '@/src/components/PrimaryButton';
import { ScreenHeader } from '@/src/components/ScreenHeader';
import {
    createProgram,
    dayTitle,
    daySpokenName,
    deleteProgram,
    getProgram,
    toDayIndex,
    updateProgram,
    WEEKDAY_NAMES,
    WEEKDAY_SHORT,
} from '@/src/services/api/programs';
import { isPlanRequiredError } from '@/src/services/plan-access';
import { useAppState } from '@/src/state/app-state';
import { usePlan } from '@/src/state/use-plan';
import { getThemeColors } from '@/src/theme/colors';

const EXERCISE_CATALOG = [
    { id: 'squat', name: 'Squat', label: 'Squat' },
    { id: 'pushup', name: 'Push-up', label: 'Push-up' },
    { id: 'lunge', name: 'Lunge', label: 'Lunge' },
    { id: 'deadlift', name: 'Deadlift', label: 'Deadlift' },
    { id: 'bicep_curl', name: 'Bicep curl', label: 'Bicep curl' },
    { id: 'shoulder_press', name: 'Shoulder press', label: 'Shoulder press' },
    { id: 'situp', name: 'Sit-up', label: 'Sit-up' },
    { id: 'jumping_jack', name: 'Jumping jack', label: 'Jumping jack' },
    { id: 'high_knees', name: 'High knees', label: 'High knees' },
    { id: 'mountain_climber', name: 'Mountain climber', label: 'Mountain climber' },
    { id: 'plank', name: 'Plank', label: 'Plank (sec)' },
    { id: 'wall_sit', name: 'Wall sit', label: 'Wall sit (sec)' },
];

const LOAD_BEARING = new Set(['squat', 'lunge', 'deadlift', 'bicep_curl', 'shoulder_press']);
const TIMED = new Set(['plank', 'wall_sit']);
const WEEK_OPTIONS = [1, 2, 3, 4];

const nameFor = (exerciseId) => EXERCISE_CATALOG.find((e) => e.id === exerciseId)?.name ?? exerciseId;

function emptyDayMessage(dayIndex, weeks) {
    return `${dayTitle(dayIndex, weeks)} has no exercises. Add one, or turn the day off.`;
}

/** Move screen-reader (and on web, keyboard) focus to a pressable. */
function moveFocus(ref) {
    const node = ref.current;
    if (!node) {
        return;
    }
    if (Platform.OS === 'web') {
        node.focus?.();
        return;
    }
    const handle = findNodeHandle(node);
    if (handle) {
        AccessibilityInfo.setAccessibilityFocus(handle);
    }
}

function Stepper({ label, spokenName, value, onChange, min = 1, max = 99, step = 1, colors }) {
    const lower = () => onChange(Math.max(min, value - step));
    const raise = () => onChange(Math.min(max, value + step));
    return (
      <View style={styles.stepper}>
        <Text style={[styles.stepperLabel, { color: colors.textSecondary }]}>{label}</Text>
        <View style={styles.stepperControls}>
          <Pressable
            onPress={lower}
            disabled={value <= min}
            accessibilityRole="button"
            accessibilityLabel={`Decrease ${spokenName}`}
            accessibilityState={{ disabled: value <= min }}
            style={[styles.stepperButton, { borderColor: colors.border, opacity: value <= min ? 0.45 : 1 }]}
          >
            <Ionicons name="remove" size={18} color={colors.textPrimary} />
          </Pressable>
          <Text
            aria-live="polite"
            accessibilityLabel={`${label}: ${value}`}
            style={[styles.stepperValue, { color: colors.textPrimary }]}
          >
            {value}
          </Text>
          <Pressable
            onPress={raise}
            disabled={value >= max}
            accessibilityRole="button"
            accessibilityLabel={`Increase ${spokenName}`}
            accessibilityState={{ disabled: value >= max }}
            style={[styles.stepperButton, { borderColor: colors.border, opacity: value >= max ? 0.45 : 1 }]}
          >
            <Ionicons name="add" size={18} color={colors.textPrimary} />
          </Pressable>
        </View>
      </View>
    );
}

/** Days are kept by dayIndex; turning a day off keeps its exercises so turning it back on restores them. */
function daysFromProgram(program) {
    const state = {};
    (program?.days || []).forEach((day) => {
        state[day.dayIndex] = {
            selected: true,
            exercises: (day.exercises || []).map((e) => ({
                exerciseId: e.exerciseId,
                targetSets: e.targetSets,
                targetReps: e.targetReps,
                restSeconds: e.restSeconds,
                externalLoadKg: e.externalLoadKg ?? 0,
            })),
        };
    });
    return state;
}

export function ProgramBuilderScreen() {
    const router = useRouter();
    const { programId } = useLocalSearchParams();
    const editId = typeof programId === 'string' && programId ? programId : null;
    const { themeMode } = useAppState();
    const { can, limits } = usePlan();
    // A program can only prescribe what the trainer's own plan includes.
    const canPrescribe = (exerciseId) => limits.exerciseIds == null || limits.exerciseIds.includes(exerciseId);
    const canPrescribeLoad = can('weighted_training');
    const colors = getThemeColors(themeMode);
    const dangerStrong = colors.dangerStrong ?? '#DC2626';

    const [name, setName] = useState('');
    const [weeks, setWeeks] = useState(1);
    const [days, setDays] = useState({});
    const [isSaving, setIsSaving] = useState(false);
    const [isLoading, setIsLoading] = useState(Boolean(editId));
    const [loadError, setLoadError] = useState('');
    const [pickingForDay, setPickingForDay] = useState(null);
    const [nameError, setNameError] = useState('');
    const [formError, setFormError] = useState('');
    // The server refused the save because of the plan: shown with a way to the plans screen.
    const [planError, setPlanError] = useState('');
    const [emptyDays, setEmptyDays] = useState([]);
    const [confirmingDelete, setConfirmingDelete] = useState(false);
    const [isDeleting, setIsDeleting] = useState(false);
    const [deleteError, setDeleteError] = useState('');

    const scrollRef = useRef(null);
    const nameRef = useRef(null);
    const keepRef = useRef(null);

    useEffect(() => {
        if (!editId) {
            return undefined;
        }
        let active = true;
        (async () => {
            try {
                const program = await getProgram(editId);
                if (!active) {
                    return;
                }
                setName(program.name);
                setWeeks(Math.min(4, Math.max(1, program.weeks || 1)));
                setDays(daysFromProgram(program));
            } catch (err) {
                if (active) {
                    setLoadError(err?.message || 'Could not load this program.');
                }
            } finally {
                if (active) {
                    setIsLoading(false);
                }
            }
        })();
        return () => {
            active = false;
        };
    }, [editId]);

    useEffect(() => {
        if (confirmingDelete) {
            moveFocus(keepRef);
        }
    }, [confirmingDelete]);

    const cycleLength = weeks * 7;
    const selectedIndexes = Object.keys(days)
        .map(Number)
        .filter((index) => index <= cycleLength && days[index]?.selected)
        .sort((a, b) => a - b);

    const clearDayError = (dayIndex) => {
        setEmptyDays((prev) => prev.filter((index) => index !== dayIndex));
        setFormError('');
    };

    const toggleDay = (dayIndex) => {
        setDays((prev) => {
            const current = prev[dayIndex] ?? { selected: false, exercises: [] };
            return { ...prev, [dayIndex]: { ...current, selected: !current.selected } };
        });
        clearDayError(dayIndex);
    };

    const changeDay = (dayIndex, change) => {
        setDays((prev) => ({ ...prev, [dayIndex]: { ...prev[dayIndex], exercises: change(prev[dayIndex].exercises) } }));
    };

    const addExercise = (dayIndex, exerciseId) => {
        changeDay(dayIndex, (list) => [
            ...list,
            {
                exerciseId,
                targetSets: 3,
                targetReps: TIMED.has(exerciseId) ? 30 : 10,
                restSeconds: 60,
                externalLoadKg: 0,
            },
        ]);
        clearDayError(dayIndex);
        setPickingForDay(null);
    };

    const updateExercise = (dayIndex, position, patch) => {
        changeDay(dayIndex, (list) => list.map((e, i) => (i === position ? { ...e, ...patch } : e)));
    };

    const removeExercise = (dayIndex, position) => {
        changeDay(dayIndex, (list) => list.filter((_, i) => i !== position));
    };

    const save = async () => {
        const trimmed = name.trim();
        const empty = selectedIndexes.filter((index) => days[index].exercises.length === 0);
        const nextNameError = trimmed ? '' : 'Give the program a name.';
        let nextFormError = '';
        if (empty.length > 0) {
            nextFormError = emptyDayMessage(empty[0], weeks);
        } else if (selectedIndexes.length === 0) {
            nextFormError = 'Add at least one training day with an exercise.';
        }
        setNameError(nextNameError);
        setFormError(nextFormError);
        setEmptyDays(empty);
        if (nextNameError) {
            scrollRef.current?.scrollTo?.({ y: 0, animated: true });
            setTimeout(() => nameRef.current?.focus?.(), 50);
            return;
        }
        if (nextFormError) {
            return;
        }

        const payload = {
            name: trimmed,
            weeks,
            days: selectedIndexes.map((dayIndex) => ({
                dayIndex,
                exercises: days[dayIndex].exercises.map((e) => ({
                    exerciseId: e.exerciseId,
                    targetSets: e.targetSets,
                    targetReps: e.targetReps,
                    restSeconds: e.restSeconds,
                    externalLoadKg: canPrescribeLoad && LOAD_BEARING.has(e.exerciseId) && e.externalLoadKg > 0 ? e.externalLoadKg : null,
                })),
            })),
        };
        setIsSaving(true);
        setPlanError('');
        try {
            if (editId) {
                await updateProgram(editId, payload);
            } else {
                await createProgram(payload);
            }
            router.back();
        } catch (err) {
            if (isPlanRequiredError(err)) {
                setPlanError(err.message || 'This program uses something your plan does not include.');
                return;
            }
            setFormError(err?.message ? `Could not save the program. ${err.message}` : 'Could not save the program. Try again.');
        } finally {
            setIsSaving(false);
        }
    };

    const removeProgram = async () => {
        setIsDeleting(true);
        setDeleteError('');
        try {
            await deleteProgram(editId);
            router.back();
        } catch (err) {
            setDeleteError(err?.message ? `Could not delete the program. ${err.message}` : 'Could not delete the program. Try again.');
        } finally {
            setIsDeleting(false);
        }
    };

    const helperText = weeks > 1
        ? `Pick the training days for each week. After week ${weeks}, the plan starts again at week 1.`
        : 'Pick the training days. The week repeats until you assign a different program.';

    if (isLoading || loadError) {
        return (<SafeAreaView style={[styles.safe, { backgroundColor: colors.background }]}>
          <View style={styles.container}>
            <ScreenHeader showBack icon="construct-outline" title="Edit program" />
            <Text accessibilityRole={loadError ? 'alert' : undefined} style={[styles.helper, { color: loadError ? colors.danger : colors.textSecondary }]}>
              {loadError || 'Loading the program…'}
            </Text>
          </View>
        </SafeAreaView>);
    }

    return (<SafeAreaView style={[styles.safe, { backgroundColor: colors.background }]}>
      <ScrollView ref={scrollRef} contentContainerStyle={styles.container} keyboardShouldPersistTaps="handled">
        <ScreenHeader
          showBack
          icon="construct-outline"
          title={editId ? 'Edit program' : 'New program'}
          subtitle="Pick the weekdays your client trains."
        />

        <Card style={styles.formCard}>
          <Input
            ref={nameRef}
            icon="text-outline"
            label="Program name"
            value={name}
            placeholder="e.g. Beginner full body"
            autoCapitalize="sentences"
            error={nameError}
            onChangeText={(text) => {
                setName(text);
                if (nameError && text.trim()) {
                    setNameError('');
                }
            }}
          />

          <View style={styles.group}>
            <Text style={[styles.groupLabel, { color: colors.textSecondary }]}>
              Program length
            </Text>
            <View style={styles.segmentRow} accessibilityRole="radiogroup" accessibilityLabel="Program length">
              {WEEK_OPTIONS.map((option) => {
                  const checked = option === weeks;
                  return (
                    <Pressable
                      key={option}
                      onPress={() => setWeeks(option)}
                      accessibilityRole="radio"
                      accessibilityState={{ checked }}
                      aria-checked={checked}
                      accessibilityLabel={`${option} week${option > 1 ? 's' : ''}`}
                      style={[
                          styles.segment,
                          {
                              borderColor: checked ? colors.brandAlt : colors.border,
                              backgroundColor: checked ? `${colors.brandAlt}22` : colors.surfaceAlt,
                          },
                      ]}
                    >
                      <Text style={[styles.segmentText, { color: colors.textPrimary }]}>
                        {option} week{option > 1 ? 's' : ''}
                      </Text>
                    </Pressable>
                  );
              })}
            </View>
          </View>

          <Text style={[styles.helper, { color: colors.textSecondary }]}>{helperText}</Text>

          {Array.from({ length: weeks }, (_, w) => w + 1).map((week) => (
            <View key={week} style={styles.group}>
              <Text style={[styles.groupLabel, { color: colors.textSecondary }]}>
                {weeks > 1 ? `Week ${week}` : 'Training days'}
              </Text>
              <View style={styles.weekdayRow}>
                {WEEKDAY_SHORT.map((short, weekday) => {
                    const dayIndex = toDayIndex(week, weekday);
                    const checked = Boolean(days[dayIndex]?.selected);
                    return (
                      <Pressable
                        key={short}
                        onPress={() => toggleDay(dayIndex)}
                        accessibilityRole="checkbox"
                        accessibilityState={{ checked }}
                        aria-checked={checked}
                        accessibilityLabel={`Week ${week} ${WEEKDAY_NAMES[weekday]}`}
                        style={[
                            styles.weekday,
                            {
                                borderColor: checked ? colors.brandAlt : colors.border,
                                backgroundColor: checked ? colors.brandAlt : colors.surfaceAlt,
                            },
                        ]}
                      >
                        <Text style={[styles.weekdayText, { color: checked ? (colors.onBrandAlt ?? colors.background) : colors.textPrimary }]}>
                          {short}
                        </Text>
                      </Pressable>
                    );
                })}
              </View>
            </View>
          ))}
        </Card>

        {selectedIndexes.map((dayIndex) => {
            const day = days[dayIndex];
            const spoken = daySpokenName(dayIndex);
            const isEmptyError = emptyDays.includes(dayIndex) && day.exercises.length === 0;
            return (
              <Card key={dayIndex} style={[styles.dayCard, isEmptyError ? { borderColor: colors.danger } : null]}>
                <Text accessibilityRole="header" style={[styles.dayTitle, { color: colors.textPrimary }]}>
                  {dayTitle(dayIndex, weeks)}
                </Text>
                {isEmptyError ? (
                  <Text style={[styles.errorText, { color: colors.danger }]}>
                    No exercises yet. Add one, or turn the day off.
                  </Text>
                ) : null}

                {day.exercises.map((exercise, position) => {
                    const timed = TIMED.has(exercise.exerciseId);
                    const exerciseName = nameFor(exercise.exerciseId);
                    return (
                      <View key={`${exercise.exerciseId}-${position}`} style={[styles.exerciseBlock, { borderColor: colors.border }]}>
                        <View style={styles.exerciseHeader}>
                          <Text style={[styles.exerciseName, { color: colors.textPrimary }]}>{exerciseName}</Text>
                          <Pressable
                            onPress={() => removeExercise(dayIndex, position)}
                            accessibilityRole="button"
                            accessibilityLabel={`Remove ${exerciseName} from ${spoken}`}
                            style={styles.iconButton}
                          >
                            <Ionicons name="close-circle-outline" size={22} color={colors.textSecondary} />
                          </Pressable>
                        </View>
                        <Stepper
                          label="Sets"
                          spokenName="sets"
                          value={exercise.targetSets}
                          onChange={(v) => updateExercise(dayIndex, position, { targetSets: v })}
                          min={1}
                          max={10}
                          colors={colors}
                        />
                        <Stepper
                          label={timed ? 'Hold (sec)' : 'Reps'}
                          spokenName={timed ? 'hold seconds' : 'reps'}
                          value={exercise.targetReps}
                          onChange={(v) => updateExercise(dayIndex, position, { targetReps: v })}
                          min={timed ? 5 : 1}
                          max={200}
                          step={timed ? 5 : 1}
                          colors={colors}
                        />
                        <Stepper
                          label="Rest (sec)"
                          spokenName="rest seconds"
                          value={exercise.restSeconds}
                          onChange={(v) => updateExercise(dayIndex, position, { restSeconds: v })}
                          min={0}
                          max={300}
                          step={15}
                          colors={colors}
                        />
                        {canPrescribeLoad && LOAD_BEARING.has(exercise.exerciseId) ? (
                          <Stepper
                            label="Load (kg)"
                            spokenName="load"
                            value={exercise.externalLoadKg}
                            onChange={(v) => updateExercise(dayIndex, position, { externalLoadKg: v })}
                            min={0}
                            max={200}
                            step={2.5}
                            colors={colors}
                          />
                        ) : null}
                      </View>
                    );
                })}

                {pickingForDay === dayIndex ? (
                  <View style={styles.pickerWrap}>
                    {EXERCISE_CATALOG.map((entry) => {
                        const isLocked = !canPrescribe(entry.id);
                        return (
                          <Pressable
                            key={entry.id}
                            onPress={() => (isLocked ? router.push('/(app)/plans') : addExercise(dayIndex, entry.id))}
                            accessibilityRole="button"
                            accessibilityLabel={isLocked ? `${entry.name}, locked. See plans` : `Add ${entry.name}`}
                            style={[
                                styles.pickerChip,
                                { borderColor: colors.border, backgroundColor: colors.surfaceAlt },
                                isLocked && styles.pickerChipLocked,
                            ]}
                          >
                            {isLocked ? <Ionicons name="lock-closed" size={12} color={colors.warning} aria-hidden /> : null}
                            <Text style={[styles.pickerChipText, { color: colors.textPrimary }]}>{entry.label}</Text>
                          </Pressable>
                        );
                    })}
                  </View>
                ) : (
                  <PrimaryButton
                    icon="add-outline"
                    title="Add exercise"
                    variant="secondary"
                    accessibilityRole="button"
                    accessibilityLabel={`Add exercise to ${dayTitle(dayIndex, weeks)}`}
                    onPress={() => setPickingForDay(dayIndex)}
                  />
                )}
              </Card>
            );
        })}

        {formError ? (
          <Text accessibilityRole="alert" style={[styles.errorText, { color: colors.danger }]}>{formError}</Text>
        ) : null}
        {planError ? (
          <View role="alert" accessibilityLiveRegion="assertive">
            <LockedNotice title="Not included in your plan" message={planError} />
          </View>
        ) : null}
        <PrimaryButton
          icon="save-outline"
          title={isSaving ? 'Saving…' : editId ? 'Save changes' : 'Save program'}
          accessibilityRole="button"
          accessibilityLabel={editId ? 'Save changes' : 'Save program'}
          onPress={save}
          disabled={isSaving}
        />

        {editId ? (
          <View style={styles.deleteArea}>
            {confirmingDelete ? (
              <Card style={[styles.confirmCard, { borderColor: colors.danger }]}>
                <Text accessibilityRole="alert" style={[styles.confirmText, { color: colors.textPrimary }]}>
                  Delete this program? Clients assigned to it will lose it.
                </Text>
                <View style={styles.confirmRow}>
                  <PrimaryButton
                    ref={keepRef}
                    title="Keep"
                    variant="secondary"
                    accessibilityRole="button"
                    accessibilityLabel="Keep"
                    style={styles.confirmButton}
                    onPress={() => {
                        setConfirmingDelete(false);
                        setDeleteError('');
                    }}
                  />
                  <PrimaryButton
                    title={isDeleting ? 'Deleting…' : 'Delete'}
                    accessibilityRole="button"
                    accessibilityLabel="Delete"
                    disabled={isDeleting}
                    style={[styles.confirmButton, { backgroundColor: dangerStrong, borderColor: dangerStrong }]}
                    onPress={removeProgram}
                  />
                </View>
                {deleteError ? (
                  <Text accessibilityRole="alert" style={[styles.errorText, { color: colors.danger }]}>{deleteError}</Text>
                ) : null}
              </Card>
            ) : (
              <Pressable
                onPress={() => setConfirmingDelete(true)}
                accessibilityRole="button"
                accessibilityLabel="Delete program"
                style={[styles.deleteButton, { borderColor: colors.danger }]}
              >
                <Ionicons name="trash-outline" size={18} color={colors.danger} />
                <Text style={[styles.deleteText, { color: colors.danger }]}>Delete program</Text>
              </Pressable>
            )}
          </View>
        ) : null}
      </ScrollView>
    </SafeAreaView>);
}

const styles = StyleSheet.create({
    safe: { flex: 1 },
    container: { padding: 16, gap: 14, paddingBottom: 40 },
    formCard: { gap: 14, padding: 12 },
    group: { gap: 8 },
    groupLabel: { fontSize: 13, fontWeight: '700' },
    helper: { fontSize: 13, lineHeight: 18, fontWeight: '600' },
    segmentRow: { flexDirection: 'row', gap: 6 },
    segment: {
        flex: 1,
        minHeight: 44,
        borderWidth: 1,
        borderRadius: 8,
        alignItems: 'center',
        justifyContent: 'center',
        paddingHorizontal: 4,
    },
    segmentText: { fontSize: 13, fontWeight: '800' },
    weekdayRow: { flexDirection: 'row', flexWrap: 'wrap', gap: 3 },
    weekday: {
        flexGrow: 1,
        flexBasis: 44,
        minWidth: 44,
        minHeight: 44,
        borderWidth: 1,
        borderRadius: 8,
        alignItems: 'center',
        justifyContent: 'center',
    },
    weekdayText: { fontSize: 12, fontWeight: '900' },
    dayCard: { gap: 10 },
    dayTitle: { fontSize: 16, fontWeight: '900' },
    exerciseBlock: { borderWidth: 1, borderRadius: 10, padding: 12, gap: 8 },
    exerciseHeader: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' },
    exerciseName: { fontWeight: '900', fontSize: 15 },
    iconButton: { width: 44, height: 44, alignItems: 'center', justifyContent: 'center', marginRight: -10 },
    stepper: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' },
    stepperLabel: { fontSize: 13, fontWeight: '700', flex: 1 },
    stepperControls: { flexDirection: 'row', alignItems: 'center', gap: 8 },
    stepperButton: {
        width: 44,
        height: 44,
        borderRadius: 8,
        borderWidth: 1,
        alignItems: 'center',
        justifyContent: 'center',
    },
    stepperValue: { minWidth: 44, textAlign: 'center', fontWeight: '900', fontSize: 15 },
    pickerWrap: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
    pickerChipLocked: { opacity: 0.6 },
    pickerChip: {
        flexDirection: 'row',
        gap: 5,
        minHeight: 44,
        minWidth: 44,
        borderWidth: 1,
        borderRadius: 999,
        paddingHorizontal: 14,
        alignItems: 'center',
        justifyContent: 'center',
    },
    pickerChipText: { fontSize: 13, fontWeight: '800' },
    errorText: { fontSize: 14, lineHeight: 20, fontWeight: '700' },
    deleteArea: { marginTop: 10 },
    deleteButton: {
        minHeight: 48,
        borderWidth: 1,
        borderRadius: 8,
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'center',
        gap: 8,
    },
    deleteText: { fontSize: 16, fontWeight: '800' },
    confirmCard: { gap: 12 },
    confirmText: { fontSize: 15, lineHeight: 21, fontWeight: '700' },
    confirmRow: { flexDirection: 'row', gap: 10 },
    confirmButton: { flex: 1 },
});
