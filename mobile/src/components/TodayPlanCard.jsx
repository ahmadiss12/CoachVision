import { Ionicons } from '@expo/vector-icons';
import { useFocusEffect, useRouter } from 'expo-router';
import React, { useCallback, useEffect, useState } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';
import { Card } from '@/src/components/Card';
import { PrimaryButton } from '@/src/components/PrimaryButton';
import { getTodayPlan, splitDayIndex, WEEKDAY_NAMES } from '@/src/services/api/programs';
import { formatDate, toDate } from '@/src/services/format';
import { useAppState } from '@/src/state/app-state';

const LEVEL_TONES = { low: 'success', moderate: 'warning', high: 'danger' };

/**
 * "Wednesday · Week 1 of 2", "Wednesday" (1-week program) or "Rest day · Wednesday".
 * Older assignments that started mid-week don't line up with weekdays, so they keep "Day N of M".
 */
function planTitle(plan) {
    const start = toDate(plan.startDate);
    if (!plan.dayIndex) {
        return start && start > new Date() ? `Starts ${formatDate(start)}` : 'Rest day';
    }
    const startsOnMonday = start ? start.getDay() === 1 : false;
    if (!startsOnMonday) {
        return plan.restDay ? 'Rest day' : `Day ${plan.dayIndex} of ${plan.cycleLength}`;
    }
    const { week, weekday } = splitDayIndex(plan.dayIndex);
    const weekdayName = WEEKDAY_NAMES[weekday];
    if (plan.restDay) {
        return `Rest day · ${weekdayName}`;
    }
    const totalWeeks = Math.max(1, Math.round((plan.cycleLength || 7) / 7));
    return totalWeeks > 1 ? `${weekdayName} · Week ${week} of ${totalWeeks}` : weekdayName;
}

/** Spoken name of an exercise row: "Start" followed by the row's visible text, in order. */
function rowLabel(item, wasAdjusted) {
    return [
        `Start ${item.exerciseName}`,
        wasAdjusted ? `${item.prescribedSets}×${item.prescribedReps}` : null,
        `${item.adjustedSets}×${item.adjustedReps}`,
        item.externalLoadKg ? `@${item.externalLoadKg}kg` : null,
        item.adjustmentNote || null,
        `${item.readinessScore} out of 100 ready`,
    ].filter(Boolean).join(', ');
}

function restMessage(plan) {
    if (!plan.dayIndex && plan.startDate) {
        return `Your plan starts on ${formatDate(plan.startDate)}.`;
    }
    return plan.message || 'No training today. Rest and recover.';
}

export function TodayPlanCard({ colors, onPlanChange }) {
    const router = useRouter();
    const { ensureFreshAccessToken } = useAppState();
    const [plan, setPlan] = useState(null);
    const hasActivePlan = Boolean(plan?.hasPlan);

    // Home hides its own suggestions while a coach's plan is the thing to do today.
    useEffect(() => {
        onPlanChange?.(hasActivePlan);
    }, [hasActivePlan, onPlanChange]);

    const load = useCallback(async () => {
        try {
            setPlan(await getTodayPlan());
        } catch (err) {
            if (err?.status === 401 && (await ensureFreshAccessToken())) {
                try {
                    setPlan(await getTodayPlan());
                } catch {
                    setPlan(null);
                }
            } else {
                setPlan(null);
            }
        }
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    // Home stays mounted, so reload when it is shown again: a coach may have
    // assigned a program, or today's workout may just have been done.
    useFocusEffect(
        useCallback(() => {
            load();
        }, [load]),
    );

    if (!plan || !plan.hasPlan) {
        return null;
    }

    const levelColor = (level) => colors[LEVEL_TONES[level] ?? 'warning'] ?? colors.brandAlt;
    const startExercise = (item) =>
        router.push({
            pathname: '/(app)/workout-setup',
            params: {
                exerciseId: item.exerciseId,
                targetSets: String(item.adjustedSets),
                targetReps: String(item.adjustedReps),
                externalLoadKg: item.externalLoadKg != null ? String(item.externalLoadKg) : undefined,
                assignmentId: plan.assignmentId ?? undefined,
            },
        });
    const firstExercise = plan.restDay ? null : plan.exercises[0];

    return (
      <Card style={styles.card}>
        <View style={styles.headerRow}>
          <View style={[styles.headerIcon, { backgroundColor: `${colors.brandAlt}22` }]}>
            <Ionicons name="clipboard-outline" size={20} color={colors.brandAlt} />
          </View>
          <View style={styles.headerCopy}>
            <Text style={[styles.eyebrow, { color: colors.textSecondary }]}>
              Today&apos;s plan · {plan.programName}
            </Text>
            <Text style={[styles.title, { color: colors.textPrimary }]}>
              {planTitle(plan)}
            </Text>
            {plan.trainerName ? (
              <Text style={[styles.coach, { color: colors.textSecondary }]}>Coach: {plan.trainerName}</Text>
            ) : null}
          </View>
        </View>

        {plan.restDay ? (
          <Text style={[styles.restText, { color: colors.textSecondary }]}>
            {restMessage(plan)}
          </Text>
        ) : (
          plan.exercises.map((item) => {
            const wasAdjusted = item.adjustedReps !== item.prescribedReps || item.adjustedSets !== item.prescribedSets;
            return (
              <Pressable
                key={item.exerciseId}
                onPress={() => startExercise(item)}
                accessibilityRole="button"
                accessibilityLabel={rowLabel(item, wasAdjusted)}
                style={[styles.exerciseRow, { borderTopColor: colors.border }]}
              >
                <View style={styles.exerciseCopy}>
                  <Text style={[styles.exerciseName, { color: colors.textPrimary }]}>{item.exerciseName}</Text>
                  <View style={styles.targetLine}>
                    {wasAdjusted ? (
                      <Text style={[styles.struck, { color: colors.textSecondary }]}>
                        {item.prescribedSets}×{item.prescribedReps}
                      </Text>
                    ) : null}
                    <Text style={[styles.target, { color: colors.textPrimary }]}>
                      {item.adjustedSets}×{item.adjustedReps}
                    </Text>
                    {item.externalLoadKg ? (
                      <Text style={[styles.load, { color: colors.textSecondary }]}>@{item.externalLoadKg}kg</Text>
                    ) : null}
                  </View>
                  {item.adjustmentNote ? (
                    <Text style={[styles.note, { color: levelColor(item.fatigueLevel) }]}>{item.adjustmentNote}</Text>
                  ) : null}
                </View>
                <View style={[styles.readinessPill, { backgroundColor: `${levelColor(item.fatigueLevel)}1A` }]}>
                  <Text style={[styles.readinessValue, { color: levelColor(item.fatigueLevel) }]}>
                    {item.readinessScore}
                  </Text>
                  <Text style={[styles.readinessLabel, { color: colors.textSecondary }]}>ready /100</Text>
                </View>
                <Ionicons name="play-circle-outline" size={26} color={colors.brandAlt} />
              </Pressable>
            );
          })
        )}
        {plan.dayNotes ? (
          <Text style={[styles.dayNotes, { color: colors.textSecondary }]}>{plan.dayNotes}</Text>
        ) : null}
        {firstExercise ? (
          <PrimaryButton
            icon="play-circle-outline"
            title={`Start with ${firstExercise.exerciseName}`}
            accessibilityRole="button"
            accessibilityLabel={`Start with ${firstExercise.exerciseName}`}
            onPress={() => startExercise(firstExercise)}
          />
        ) : null}
      </Card>
    );
}

const styles = StyleSheet.create({
    card: { gap: 10 },
    headerRow: { flexDirection: 'row', alignItems: 'center', gap: 12 },
    headerIcon: {
        width: 44,
        height: 44,
        borderRadius: 8,
        alignItems: 'center',
        justifyContent: 'center',
    },
    headerCopy: { flex: 1, minWidth: 0 },
    eyebrow: { fontSize: 12, fontWeight: '800', textTransform: 'uppercase' },
    title: { fontSize: 18, fontWeight: '900', marginTop: 2 },
    coach: { fontSize: 12, fontWeight: '700', marginTop: 1 },
    restText: { fontSize: 14, lineHeight: 20, fontWeight: '600' },
    exerciseRow: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 10,
        paddingTop: 10,
        borderTopWidth: StyleSheet.hairlineWidth,
    },
    exerciseCopy: { flex: 1, minWidth: 0 },
    exerciseName: { fontWeight: '900', fontSize: 15 },
    targetLine: { flexDirection: 'row', alignItems: 'center', gap: 6, marginTop: 2 },
    struck: { fontSize: 13, fontWeight: '700', textDecorationLine: 'line-through' },
    target: { fontSize: 14, fontWeight: '900' },
    load: { fontSize: 12, fontWeight: '800' },
    note: { fontSize: 11, fontWeight: '700', marginTop: 3, lineHeight: 15 },
    readinessPill: {
        width: 52,
        minHeight: 44,
        borderRadius: 8,
        alignItems: 'center',
        justifyContent: 'center',
    },
    readinessValue: { fontSize: 16, fontWeight: '900' },
    readinessLabel: { fontSize: 9, fontWeight: '800' },
    dayNotes: { fontSize: 12, fontWeight: '600', fontStyle: 'italic' },
});
