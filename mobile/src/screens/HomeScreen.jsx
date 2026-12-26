import { Ionicons, MaterialCommunityIcons } from '@expo/vector-icons';
import { useRouter } from 'expo-router';
import React, { useState } from 'react';
import { Pressable, ScrollView, StyleSheet, Text, useWindowDimensions, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { PrimaryButton } from '@/src/components/PrimaryButton';
import { ProgressRing } from '@/src/components/ProgressRing';
import { TodayPlanCard } from '@/src/components/TodayPlanCard';
import { getExerciseMetadata } from '@/src/constants/exercise-metadata';
import { exerciseIcon } from '@/src/services/exercise-icons';
import { isScored } from '@/src/services/fatigue-plan';
import { formatDate, formatDateTime, formatDuration } from '@/src/services/format';
import { getFirstName, useAppState } from '@/src/state/app-state';
import { getThemeColors } from '@/src/theme/colors';

const DAY_MS = 24 * 60 * 60 * 1000;
const WEEKDAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];

function buildSuggestedPlan(input) {
    const { targetWeightLeft, currentBodyFat, targetBodyFat } = input;
    const bodyFatGap = currentBodyFat !== null && targetBodyFat !== null ? currentBodyFat - targetBodyFat : 0;
    const needsFatLoss = (targetWeightLeft !== null && targetWeightLeft > 1) || bodyFatGap > 1.5;
    const needsGain = targetWeightLeft !== null && targetWeightLeft < -1;
    if (needsFatLoss) {
        return {
            focus: 'Fat loss + endurance',
            weeklySessions: 5,
            plan: [
                { name: 'Circuit Squat', exercise: 'squat', sets: 4, reps: '15', intensity: 'High' },
                { name: 'Push-up', exercise: 'pushup', sets: 4, reps: '12-15', intensity: 'Moderate' },
                { name: 'High Knees', exercise: 'high_knees', sets: 5, reps: '40 sec', intensity: 'High' },
            ],
        };
    }
    if (needsGain) {
        return {
            focus: 'Strength + muscle gain',
            weeklySessions: 4,
            plan: [
                { name: 'Squat', exercise: 'squat', sets: 5, reps: '8-10', intensity: 'High' },
                { name: 'Lunge', exercise: 'lunge', sets: 4, reps: '10 each leg', intensity: 'Moderate' },
                { name: 'Plank', exercise: 'plank', sets: 4, reps: '45 sec', intensity: 'Moderate' },
            ],
        };
    }
    return {
        focus: 'Recomposition + consistency',
        weeklySessions: 4,
        plan: [
            { name: 'Squat', exercise: 'squat', sets: 4, reps: '12', intensity: 'Moderate' },
            { name: 'Push-up', exercise: 'pushup', sets: 4, reps: '10-12', intensity: 'Moderate' },
            { name: 'Jumping Jack', exercise: 'jumping_jack', sets: 4, reps: '30 sec', intensity: 'Low' },
        ],
    };
}

// Status in words so it does not depend on color (WCAG 1.4.1).
function describeWeightGoal(kgAboveTarget) {
    if (kgAboveTarget === null || !Number.isFinite(kgAboveTarget)) {
        return 'No target set';
    }
    if (Math.abs(kgAboveTarget) <= 0.5) {
        return 'On target';
    }
    const kg = Math.abs(kgAboveTarget);
    return kgAboveTarget > 0 ? `${kg} kg above target` : `${kg} kg below target`;
}

function endedMs(item) {
    const value = new Date(item?.endedAt ?? item?.startedAt ?? 0).getTime();
    return Number.isFinite(value) ? value : 0;
}

function startOfDay(date) {
    return new Date(date.getFullYear(), date.getMonth(), date.getDate());
}

function dayKey(date) {
    return `${date.getFullYear()}-${date.getMonth()}-${date.getDate()}`;
}

function greetingFor(now) {
    const hour = now.getHours();
    if (hour < 12) {
        return { text: 'Good morning', icon: 'sunny-outline' };
    }
    if (hour < 18) {
        return { text: 'Good afternoon', icon: 'partly-sunny-outline' };
    }
    return { text: 'Good evening', icon: 'moon-outline' };
}

/**
 * The last 7 calendar days (oldest first, today last), which days had a
 * workout, and the streak of days in a row that ends today or yesterday.
 */
function describeWeek(history, now) {
    const today = startOfDay(now);
    const doneDays = new Set(history.map((item) => dayKey(new Date(endedMs(item)))));
    const days = [];
    for (let back = 6; back >= 0; back -= 1) {
        const date = new Date(today.getTime() - back * DAY_MS);
        days.push({ date, done: doneDays.has(dayKey(date)), isToday: back === 0 });
    }
    let cursor = doneDays.has(dayKey(today)) ? today : new Date(today.getTime() - DAY_MS);
    let streak = 0;
    while (doneDays.has(dayKey(cursor))) {
        streak += 1;
        cursor = new Date(cursor.getTime() - DAY_MS);
    }
    const windowStart = days[0].date.getTime();
    const thisWeek = history.filter((item) => endedMs(item) >= windowStart);
    return {
        days,
        streak,
        sessions: thisWeek.length,
        seconds: thisWeek.reduce((sum, item) => sum + (Number(item.durationSec) || 0), 0),
    };
}

function headline({ hasWorkouts, sessions, target }) {
    if (!hasWorkouts) {
        return "Let's get your first workout in.";
    }
    if (!target) return 'Set a weekly goal in Settings whenever you’re ready.';
    if (sessions >= target) {
        return 'Week goal reached. Nice work.';
    }
    const left = target - sessions;
    return `${left} more ${left === 1 ? 'workout' : 'workouts'} to reach your week goal.`;
}

/** "4 sets × 15 reps", "5 sets × 40 sec", "4 sets × 10 each leg". */
function describeSets(item) {
    const reps = String(item.reps ?? '').trim();
    const unit = /^\d+(\s*-\s*\d+)?$/.test(reps) ? ' reps' : '';
    return `${item.sets} sets × ${reps}${unit}`;
}

export function HomeScreen() {
    const router = useRouter();
    const { authUser, history, sessionCount, profile, goals, bodyMetrics, themeMode } = useAppState();
    const colors = getThemeColors(themeMode);
    const { width, fontScale } = useWindowDimensions();
    const [hasCoachPlan, setHasCoachPlan] = useState(false);
    const firstName = getFirstName(authUser);
    const now = new Date();
    const greeting = greetingFor(now);
    const sorted = [...history].sort((a, b) => endedMs(a) - endedMs(b));
    const newest = sorted[sorted.length - 1] ?? null;
    // sessionCount comes from the server and also counts workouts older than the
    // plan's history window, which are not in `history`.
    const hasWorkouts = Boolean(newest) || sessionCount > 0;
    const totalSessions = Math.max(Number(sessionCount) || 0, history.length);
    const week = describeWeek(history, now);
    const weeklyTarget = goals?.weeklyWorkoutTarget ?? null;
    const goalReached = weeklyTarget != null && week.sessions >= weeklyTarget;
    const targetWeightLeft = profile?.weightKg != null && goals?.targetWeightKg != null ? Number((profile.weightKg - goals.targetWeightKg).toFixed(1)) : null;
    const latestBodyEntry = bodyMetrics[0];
    const checkInDue = !latestBodyEntry || now.getTime() - new Date(latestBodyEntry.date).getTime() > 7 * DAY_MS;
    const suggestion = buildSuggestedPlan({
        targetWeightLeft,
        currentBodyFat: profile?.bodyFatPercent ?? null,
        targetBodyFat: goals?.targetBodyFatPercent ?? null,
    });

    const scored = sorted.filter((item) => isScored(item.score));
    const latestScore = scored.length ? Math.round(Number(scored[scored.length - 1].score)) : null;
    const recentBars = sorted.slice(-7);
    const newestIsHold = newest
        ? (newest.measurementType ?? getExerciseMetadata(newest.exerciseId).measurementType) === 'hold'
        : false;
    const newestOutput = newest
        ? (newestIsHold ? `${formatDuration(newest.reps)} hold` : `${Math.round(Number(newest.reps) || 0)} reps`)
        : null;
    const weightKg = profile?.weightKg ?? latestBodyEntry?.weightKg ?? null;

    const openHistory = () => router.push('/(app)/history');
    const startWorkout = () => router.push('/(app)/workout-setup');

    const heroTitle = hasCoachPlan ? "Follow your coach's plan" : suggestion.focus;
    // Large text or display size: put the ring above the focus text when its
    // longest word (e.g. "Recomposition") wouldn't fit beside the ring, so
    // words aren't split. 210 = page and card padding + ring + gap.
    const longestWord = Math.max(0, ...String(heroTitle || '').split(/\s+/).map((word) => word.length));
    const stackHero = longestWord * 20 * 0.62 * fontScale > width - 210;

    return (<SafeAreaView edges={['top', 'left', 'right']} style={[styles.safe, { backgroundColor: colors.background }]}>
      <ScrollView contentContainerStyle={styles.container} showsVerticalScrollIndicator={false}>
        {/* Greeting */}
        <View style={styles.header}>
          <View style={styles.headerCopy}>
            <View style={styles.dateRow}>
              <Ionicons name={greeting.icon} size={16} color={colors.warning} aria-hidden />
              <Text style={[styles.dateText, { color: colors.textSecondary }]}>{formatDate(now, now)}</Text>
            </View>
            <Text accessibilityRole="header" style={[styles.greeting, { color: colors.textPrimary }]}>
              {greeting.text}, {firstName}
            </Text>
            <Text style={[styles.headline, { color: colors.textSecondary }]}>
              {headline({ hasWorkouts, sessions: week.sessions, target: weeklyTarget })}
            </Text>
          </View>
          <Pressable
            onPress={() => router.push('/(app)/(tabs)/profile')}
            accessibilityRole="button"
            accessibilityLabel="Your profile"
            style={({ pressed }) => [styles.avatar, { backgroundColor: colors.brand, opacity: pressed ? 0.85 : 1 }]}
          >
            <Text style={styles.avatarText}>{firstName.charAt(0).toUpperCase()}</Text>
          </Pressable>
        </View>

        <TodayPlanCard colors={colors} onPlanChange={setHasCoachPlan} />

        {/* This week: goal ring, next step, last 7 days */}
        <View style={[styles.hero, { backgroundColor: colors.surface, borderColor: colors.border }]}>
          <View style={[styles.heroTop, stackHero && styles.heroTopStacked]}>
            <ProgressRing
              progress={weeklyTarget ? week.sessions / weeklyTarget : 0}
              color={goalReached ? colors.success : colors.brandAlt}
              trackColor={colors.surfaceAlt}
              accessible
              accessibilityRole="image"
              accessibilityLabel={!weeklyTarget ? `${week.sessions} workouts this week` : `${week.sessions} of ${weeklyTarget} workouts this week${goalReached ? ', goal reached' : ''}`}
            >
              <Text style={[styles.ringValue, { color: colors.textPrimary }]}>
                {week.sessions}
                <Text style={[styles.ringTarget, { color: colors.textSecondary }]}>{weeklyTarget ? `/${weeklyTarget}` : ''}</Text>
              </Text>
              <Text style={[styles.ringLabel, { color: colors.textSecondary }]}>
                {goalReached ? 'goal reached' : 'this week'}
              </Text>
            </ProgressRing>
            <View style={[styles.heroCopy, stackHero && styles.heroCopyStacked]}>
              <Text style={[styles.eyebrow, { color: colors.brandAlt }]}>
                {hasCoachPlan ? 'This week' : 'Next focus'}
              </Text>
              <Text style={[styles.heroTitle, { color: colors.textPrimary }]}>
                {heroTitle}
              </Text>
              <Text style={[styles.heroNote, { color: colors.textSecondary }]}>
                {week.seconds > 0 ? `${formatDuration(week.seconds)} trained in 7 days` : 'Nothing logged in the last 7 days'}
              </Text>
            </View>
          </View>

          {hasCoachPlan ? (
            <PrimaryButton icon="time-outline" title="Workout history" variant="secondary" onPress={openHistory} />
          ) : (
            <View style={styles.heroActions}>
              <PrimaryButton
                icon="play-circle-outline"
                title={hasWorkouts ? 'Start workout' : 'Start your first workout'}
                onPress={startWorkout}
                style={styles.heroButton}
              />
              {hasWorkouts ? (
                <Pressable
                  onPress={openHistory}
                  accessibilityRole="button"
                  accessibilityLabel="Workout history"
                  style={({ pressed }) => [styles.iconButton, { backgroundColor: colors.surfaceAlt, borderColor: colors.border, opacity: pressed ? 0.85 : 1 }]}
                >
                  <Ionicons name="time-outline" size={22} color={colors.textPrimary} aria-hidden />
                </Pressable>
              ) : null}
            </View>
          )}

          <View style={[styles.divider, { backgroundColor: colors.border }]} />

          <View
            style={styles.weekStrip}
            accessible
            accessibilityLabel={`Last 7 days: ${week.days.filter((day) => day.done).map((day) => WEEKDAYS[day.date.getDay()]).join(', ') || 'no workouts'}`}
          >
            {week.days.map((day) => (
              <View key={dayKey(day.date)} style={styles.dayCol}>
                <Text
                  numberOfLines={1}
                  adjustsFontSizeToFit
                  minimumFontScale={0.6}
                  style={[styles.dayName, { color: day.isToday ? colors.textPrimary : colors.textSecondary }]}
                >
                  {day.isToday ? 'Today' : WEEKDAYS[day.date.getDay()]}
                </Text>
                <View
                  style={[
                    styles.dayDot,
                    day.done
                      ? { backgroundColor: colors.brandAlt, borderColor: colors.brandAlt }
                      : { backgroundColor: colors.surfaceAlt, borderColor: day.isToday ? colors.brandAlt : colors.surfaceAlt },
                  ]}
                >
                  {day.done ? (
                    <Ionicons name="checkmark" size={16} color={colors.onBrandAlt} aria-hidden />
                  ) : (
                    <Text style={[styles.dayNumber, { color: colors.textSecondary }]}>{day.date.getDate()}</Text>
                  )}
                </View>
              </View>
            ))}
          </View>

          <View style={styles.heroFooter}>
            <View style={styles.streak}>
              <Ionicons name="flame" size={17} color={week.streak > 0 ? colors.warning : colors.textSecondary} aria-hidden />
              <Text style={[styles.streakText, { color: colors.textPrimary }]}>
                {week.streak > 1 ? `${week.streak}-day streak` : week.streak === 1 ? '1 day in a row' : 'Start a streak today'}
              </Text>
            </View>
            <Pressable
              onPress={() => router.push('/(app)/goals')}
              accessibilityRole="button"
              accessibilityLabel="Update goals"
              hitSlop={8}
              style={({ pressed }) => [styles.linkButton, { opacity: pressed ? 0.7 : 1 }]}
            >
              <Text style={[styles.linkText, { color: colors.brandAlt }]}>Update goals</Text>
              <Ionicons name="chevron-forward" size={15} color={colors.brandAlt} aria-hidden />
            </Pressable>
          </View>
        </View>

        {/* At a glance */}
        <View style={styles.bentoRow}>
          <Tile
            accent={colors.success}
            title="Form score"
            accessibilityHint="Opens your workout history"
            icon="ribbon-outline"
            colors={colors}
            style={styles.wide}
            onPress={openHistory}
          >
            <Text style={[styles.bigNumber, { color: colors.textPrimary }]}>
              {latestScore !== null ? latestScore : '—'}
              {latestScore !== null ? <Text style={[styles.unit, { color: colors.textSecondary }]}> /100</Text> : null}
            </Text>
            {recentBars.length ? (
              <View style={styles.bars} aria-hidden importantForAccessibility="no-hide-descendants">
                {recentBars.map((item) => {
                    const ok = isScored(item.score);
                    return (
                      <View
                        key={item.id}
                        style={[
                            styles.bar,
                            {
                                height: ok ? Math.max(8, Math.round(Number(item.score) * 0.36)) : 5,
                                backgroundColor: ok ? colors.success : colors.border,
                            },
                        ]}
                      />
                    );
                })}
              </View>
            ) : null}
            <Text style={[styles.tileNote, { color: colors.textSecondary }]}>
              {latestScore !== null ? 'Latest scored workout' : 'Your first score shows here'}
            </Text>
          </Tile>

          <Tile
            accent={colors.info}
            title="Workouts"
            accessibilityHint="Opens your workout history"
            icon="barbell-outline"
            colors={colors}
            style={styles.narrow}
            onPress={openHistory}
          >
            <View style={[styles.duePill, styles.topPill, { backgroundColor: `${colors.info}1F` }]}>
              <Ionicons name="trending-up" size={14} color={colors.info} aria-hidden />
              <Text style={[styles.dueText, { color: colors.info }]}>{week.sessions} in 7 days</Text>
            </View>
            <Text style={[styles.bigNumber, { color: colors.textPrimary }]}>{totalSessions}</Text>
            <Text style={[styles.tileNote, { color: colors.textSecondary }]}>
              {totalSessions === 1 ? 'workout in total' : 'workouts in total'}
            </Text>
          </Tile>
        </View>

        <View style={styles.bentoRow}>
          <Tile
            accent={colors.warning}
            title="Body"
            accessibilityHint="Opens body progress to update your weight"
            icon="scale-outline"
            colors={colors}
            style={styles.narrow}
            onPress={() => router.push('/(app)/body-progress')}
          >
            <Text style={[styles.bigNumber, { color: colors.textPrimary }]}>
              {weightKg ? weightKg : '—'}
              {weightKg ? <Text style={[styles.unit, { color: colors.textSecondary }]}> kg</Text> : null}
            </Text>
            <Text style={[styles.tileNote, { color: colors.textSecondary }]}>{describeWeightGoal(targetWeightLeft)}</Text>
            {checkInDue ? (
              <View style={[styles.duePill, { backgroundColor: `${colors.warning}1F` }]}>
                <Ionicons name="alert-circle-outline" size={14} color={colors.warning} aria-hidden />
                <Text style={[styles.dueText, { color: colors.warning }]}>Check-in due</Text>
              </View>
            ) : (
              <View style={[styles.duePill, { backgroundColor: `${colors.success}1F` }]}>
                <Ionicons name="checkmark-circle-outline" size={14} color={colors.success} aria-hidden />
                <Text style={[styles.dueText, { color: colors.success }]}>Up to date</Text>
              </View>
            )}
          </Tile>

          <Tile
            accent={colors.brandAlt}
            title="Last workout"
            accessibilityHint="Opens your workout history"
            icon="time-outline"
            colors={colors}
            style={styles.wide}
            onPress={openHistory}
          >
            {newest ? (
              <>
                <View style={[styles.exerciseChip, { backgroundColor: `${colors.brandAlt}1F` }]}>
                  <MaterialCommunityIcons name={exerciseIcon(newest.exerciseId)} size={22} color={colors.brandAlt} aria-hidden />
                </View>
                <Text style={[styles.tileStrong, { color: colors.textPrimary }]} numberOfLines={1}>{newest.exerciseName}</Text>
                <Text style={[styles.tileNote, { color: colors.textSecondary }]}>{newestOutput}</Text>
                <Text style={[styles.tileNote, { color: colors.textSecondary }]}>{formatDateTime(newest.endedAt, now)}</Text>
              </>
            ) : (
              <Text style={[styles.tileNote, { color: colors.textSecondary }]}>
                {hasWorkouts ? "Older than your plan's history." : 'None yet. Your first one shows here.'}
              </Text>
            )}
          </Tile>
        </View>

        {hasCoachPlan ? null : (
          <View style={[styles.suggested, { backgroundColor: colors.surface, borderColor: colors.border }]}>
            <View style={styles.suggestedHead}>
              <View style={[styles.sparkle, { backgroundColor: `${colors.brandAlt}1F` }]}>
                <Ionicons name="sparkles-outline" size={18} color={colors.brandAlt} aria-hidden />
              </View>
              <View style={styles.headerCopy}>
                <Text accessibilityRole="header" aria-level={2} style={[styles.sectionTitle, { color: colors.textPrimary }]}>
                  Suggested training
                </Text>
                <Text style={[styles.tileNote, { color: colors.textSecondary }]}>
                  {suggestion.weeklySessions} sessions a week · based on your goals
                </Text>
              </View>
            </View>
            {suggestion.plan.map((item) => (
              <TrainingRow key={item.name} item={item} colors={colors} />
            ))}
          </View>
        )}
      </ScrollView>
    </SafeAreaView>);
}

function Tile({ accent, title, icon, colors, style, onPress, accessibilityHint, children }) {
    return (
      <Pressable
        onPress={onPress}
        accessibilityRole="button"
        accessibilityHint={accessibilityHint}
        style={({ pressed }) => [
            styles.tile,
            { backgroundColor: colors.surface, borderColor: `${accent}66`, opacity: pressed ? 0.88 : 1 },
            style,
        ]}
      >
        <View style={styles.tileHead}>
          <Text style={[styles.tileTitle, { color: accent }]}>{title}</Text>
          <Ionicons name={icon} size={19} color={accent} aria-hidden />
        </View>
        <View style={styles.tileBody}>{children}</View>
      </Pressable>
    );
}

function intensityColor(intensity, colors) {
    if (intensity === 'High') {
        return colors.warning;
    }
    if (intensity === 'Low') {
        return colors.success;
    }
    return colors.info;
}

function TrainingRow({ item, colors }) {
    const tone = intensityColor(item.intensity, colors);
    return (
      <View style={[styles.trainingRow, { borderTopColor: colors.border }]}>
        <View style={[styles.trainingIcon, { backgroundColor: colors.surfaceAlt }]}>
          <MaterialCommunityIcons name={exerciseIcon(item.exercise)} size={22} color={colors.brandAlt} aria-hidden />
        </View>
        <View style={styles.trainingCopy}>
          <Text style={[styles.trainingName, { color: colors.textPrimary }]}>{item.name}</Text>
          <Text style={[styles.trainingDetail, { color: colors.textSecondary }]}>{describeSets(item)}</Text>
        </View>
        <Text style={[styles.intensityBadge, { color: tone, backgroundColor: `${tone}1F` }]}>
          {item.intensity}
        </Text>
      </View>
    );
}

const styles = StyleSheet.create({
    safe: { flex: 1 },
    container: { padding: 20, gap: 14, paddingBottom: 32 },

    header: { flexDirection: 'row', alignItems: 'flex-start', gap: 12, marginBottom: 2 },
    headerCopy: { flex: 1, minWidth: 0 },
    dateRow: { flexDirection: 'row', alignItems: 'center', gap: 6 },
    dateText: { fontSize: 14, fontWeight: '800' },
    greeting: { fontSize: 28, lineHeight: 34, fontWeight: '900', marginTop: 4 },
    headline: { fontSize: 15, lineHeight: 21, fontWeight: '700', marginTop: 4 },
    avatar: {
        width: 48,
        height: 48,
        borderRadius: 24,
        alignItems: 'center',
        justifyContent: 'center',
    },
    avatarText: { color: '#FFFFFF', fontSize: 20, fontWeight: '900' },

    hero: { borderWidth: 1, borderRadius: 22, padding: 18, gap: 16 },
    heroTop: { flexDirection: 'row', alignItems: 'center', gap: 16 },
    heroTopStacked: { flexDirection: 'column', alignItems: 'flex-start' },
    ringValue: { fontSize: 30, lineHeight: 34, fontWeight: '900', fontVariant: ['tabular-nums'] },
    ringTarget: { fontSize: 18, fontWeight: '800' },
    ringLabel: { fontSize: 11, fontWeight: '800', marginTop: 1 },
    heroCopy: { flex: 1, minWidth: 0, gap: 3 },
    heroCopyStacked: { flex: 0, alignSelf: 'stretch' },
    eyebrow: { fontSize: 12, fontWeight: '900', textTransform: 'uppercase', letterSpacing: 0.6 },
    heroTitle: { fontSize: 20, lineHeight: 25, fontWeight: '900' },
    heroNote: { fontSize: 13, lineHeight: 18, fontWeight: '700', marginTop: 2 },
    heroActions: { flexDirection: 'row', gap: 10 },
    heroButton: { flex: 1 },
    iconButton: {
        width: 48,
        height: 48,
        borderRadius: 8,
        borderWidth: 1,
        alignItems: 'center',
        justifyContent: 'center',
    },
    divider: { height: StyleSheet.hairlineWidth },
    weekStrip: { flexDirection: 'row', justifyContent: 'space-between' },
    dayCol: { alignItems: 'center', gap: 6, flex: 1 },
    dayName: { fontSize: 11, fontWeight: '800' },
    dayDot: {
        width: 34,
        height: 34,
        borderRadius: 17,
        borderWidth: 2,
        alignItems: 'center',
        justifyContent: 'center',
    },
    dayNumber: { fontSize: 13, fontWeight: '800' },
    heroFooter: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap' },
    streak: { flexDirection: 'row', alignItems: 'center', gap: 6 },
    streakText: { fontSize: 14, fontWeight: '800' },
    linkButton: { flexDirection: 'row', alignItems: 'center', gap: 2, minHeight: 44, paddingLeft: 8 },
    linkText: { fontSize: 14, fontWeight: '900' },

    bentoRow: { flexDirection: 'row', gap: 12 },
    wide: { flex: 1.25 },
    narrow: { flex: 1 },
    tile: { minWidth: 0, borderWidth: 1.5, borderRadius: 22, padding: 16, gap: 10, minHeight: 168 },
    tileHead: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: 6 },
    tileTitle: { flex: 1, fontSize: 15, fontWeight: '900' },
    tileBody: { flex: 1, justifyContent: 'flex-end', gap: 4 },
    bigNumber: { fontSize: 38, lineHeight: 44, fontWeight: '900', fontVariant: ['tabular-nums'] },
    unit: { fontSize: 15, fontWeight: '800' },
    tileStrong: { fontSize: 16, fontWeight: '900', marginTop: 4 },
    tileNote: { fontSize: 13, lineHeight: 18, fontWeight: '700' },
    bars: { flexDirection: 'row', alignItems: 'flex-end', gap: 5, height: 38, marginVertical: 2 },
    bar: { width: 9, borderRadius: 5 },
    exerciseChip: {
        width: 40,
        height: 40,
        borderRadius: 12,
        alignItems: 'center',
        justifyContent: 'center',
    },
    duePill: {
        alignSelf: 'flex-start',
        flexDirection: 'row',
        alignItems: 'center',
        gap: 4,
        borderRadius: 999,
        paddingHorizontal: 9,
        paddingVertical: 4,
        marginTop: 4,
    },
    dueText: { fontSize: 12, fontWeight: '900' },
    topPill: { marginTop: 0, marginBottom: 'auto' },

    suggested: { borderWidth: 1, borderRadius: 22, padding: 18, gap: 12 },
    suggestedHead: { flexDirection: 'row', alignItems: 'center', gap: 12 },
    sparkle: {
        width: 40,
        height: 40,
        borderRadius: 12,
        alignItems: 'center',
        justifyContent: 'center',
    },
    sectionTitle: { fontWeight: '900', fontSize: 17 },
    trainingRow: {
        borderTopWidth: StyleSheet.hairlineWidth,
        paddingTop: 12,
        flexDirection: 'row',
        alignItems: 'center',
        gap: 12,
    },
    trainingIcon: {
        width: 42,
        height: 42,
        borderRadius: 12,
        alignItems: 'center',
        justifyContent: 'center',
    },
    trainingCopy: { flex: 1, minWidth: 0 },
    trainingName: { fontSize: 15, fontWeight: '900' },
    trainingDetail: { fontSize: 13, marginTop: 2, fontWeight: '600' },
    intensityBadge: {
        borderRadius: 999,
        paddingHorizontal: 10,
        paddingVertical: 5,
        fontSize: 12,
        fontWeight: '900',
        overflow: 'hidden',
    },
});
