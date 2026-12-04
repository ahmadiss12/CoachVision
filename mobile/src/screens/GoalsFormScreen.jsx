import { Ionicons } from '@expo/vector-icons';
import { useRouter } from 'expo-router';
import React, { useState } from 'react';
import { ScrollView, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Card } from '@/src/components/Card';
import { FormErrorSummary } from '@/src/components/FormNotice';
import { Input } from '@/src/components/Input';
import { PrimaryButton } from '@/src/components/PrimaryButton';
import { ScreenHeader } from '@/src/components/ScreenHeader';
import { describeFieldErrors, withoutFieldError } from '@/src/services/validation/auth-form';
import { useAppState } from '@/src/state/app-state';
import { getThemeColors } from '@/src/theme/colors';

// "72,5" and "72.5" both mean 72.5. Null when the text is not a number.
function parseDecimal(text) {
    const cleaned = String(text ?? '').trim().replace(',', '.');
    if (!cleaned || !/^\d+(\.\d+)?$|^\.\d+$/.test(cleaned)) {
        return null;
    }
    const value = Number(cleaned);
    return Number.isFinite(value) ? value : null;
}

/** One message per field; every field is required (no made-up defaults). */
export function getGoalErrors({ targetWeightKg, targetBodyFatPercent, weeklyWorkoutTarget }) {
    const errors = {};
    const weight = parseDecimal(targetWeightKg);
    if (!String(targetWeightKg ?? '').trim()) {
        errors.targetWeightKg = 'Enter your target weight in kg.';
    } else if (weight === null || weight < 20 || weight > 400) {
        errors.targetWeightKg = 'Target weight should be between 20 and 400 kg.';
    }
    const bodyFat = parseDecimal(targetBodyFatPercent);
    if (!String(targetBodyFatPercent ?? '').trim()) {
        errors.targetBodyFatPercent = 'Enter your target body fat %.';
    } else if (bodyFat === null || bodyFat < 1 || bodyFat > 70) {
        errors.targetBodyFatPercent = 'Target body fat should be between 1% and 70%.';
    }
    const weekly = parseDecimal(weeklyWorkoutTarget);
    if (!String(weeklyWorkoutTarget ?? '').trim()) {
        errors.weeklyWorkoutTarget = 'Enter how many workouts a week you aim for.';
    } else if (weekly === null || !Number.isInteger(weekly) || weekly < 1 || weekly > 14) {
        errors.weeklyWorkoutTarget = 'Choose a whole number of workouts from 1 to 14.';
    }
    return errors;
}

export function GoalsFormScreen({ mode }) {
    const router = useRouter();
    const { goals, profile, saveGoals, themeMode } = useAppState();
    const colors = getThemeColors(themeMode);
    const [targetWeightKg, setTargetWeightKg] = useState(goals?.targetWeightKg ? String(goals.targetWeightKg) : profile?.weightKg ? String(profile.weightKg) : '');
    const [targetBodyFatPercent, setTargetBodyFatPercent] = useState(goals?.targetBodyFatPercent
        ? String(goals.targetBodyFatPercent)
        : profile?.bodyFatPercent
            ? String(profile.bodyFatPercent)
            : '');
    const [weeklyWorkoutTarget, setWeeklyWorkoutTarget] = useState(goals?.weeklyWorkoutTarget ? String(goals.weeklyWorkoutTarget) : '4');
    const [fieldErrors, setFieldErrors] = useState({});
    const edit = (field, setter) => (value) => {
        setter(value);
        setFieldErrors((current) => withoutFieldError(current, field));
    };
    const weeklyPreview = parseDecimal(weeklyWorkoutTarget);
    const onSave = () => {
        const errors = getGoalErrors({ targetWeightKg, targetBodyFatPercent, weeklyWorkoutTarget });
        setFieldErrors(errors);
        if (Object.keys(errors).length > 0) {
            return;
        }
        saveGoals({
            targetWeightKg: parseDecimal(targetWeightKg),
            targetBodyFatPercent: parseDecimal(targetBodyFatPercent),
            weeklyWorkoutTarget: parseDecimal(weeklyWorkoutTarget),
        });
        if (mode === 'onboarding') {
            router.replace('/(app)/(tabs)');
        }
        else {
            router.back();
        }
    };
    return (<SafeAreaView style={[styles.safe, { backgroundColor: colors.background }]}>
      <ScrollView contentContainerStyle={styles.container} keyboardShouldPersistTaps="handled">
        <ScreenHeader
          showBack={mode !== 'onboarding'}
          icon="flag-outline"
          title={mode === 'onboarding' ? 'Set your goals' : 'Edit goals'}
          subtitle={mode === 'onboarding'
            ? 'Targets help CoachVision tune each session.'
            : 'Adjust targets as your training changes.'}
        />

        <Card style={styles.formCard}>
          <Input icon="scale-outline" label="Target weight (kg)" value={targetWeightKg} keyboardType="decimal-pad" placeholder="e.g. 68" onChangeText={edit('targetWeightKg', setTargetWeightKg)} error={fieldErrors.targetWeightKg}/>
          <Input icon="water-outline" label="Target body fat (%)" value={targetBodyFatPercent} keyboardType="decimal-pad" placeholder="e.g. 16" onChangeText={edit('targetBodyFatPercent', setTargetBodyFatPercent)} error={fieldErrors.targetBodyFatPercent}/>
          <Input icon="calendar-number-outline" label="Workouts per week" value={weeklyWorkoutTarget} keyboardType="number-pad" placeholder="e.g. 4" onChangeText={edit('weeklyWorkoutTarget', setWeeklyWorkoutTarget)} error={fieldErrors.weeklyWorkoutTarget} hint="A whole number from 1 to 14."/>
        </Card>

        <Card style={styles.previewCard}>
          <View style={[styles.previewIcon, { backgroundColor: colors.surfaceAlt }]}>
            <Ionicons name="sparkles-outline" size={22} color={colors.brandAlt} aria-hidden />
          </View>
          <View style={styles.previewCopy}>
            <Text style={[styles.previewTitle, { color: colors.textPrimary }]}>Goal profile ready</Text>
            <Text style={[styles.previewText, { color: colors.textSecondary }]}>
              Weekly target: {Number.isInteger(weeklyPreview) && weeklyPreview >= 1 && weeklyPreview <= 14
                ? `${weeklyPreview} ${weeklyPreview === 1 ? 'session' : 'sessions'}`
                : '--'}
            </Text>
          </View>
        </Card>

        <FormErrorSummary message={describeFieldErrors(fieldErrors)} />

        <PrimaryButton
          icon="checkmark-circle-outline"
          title={mode === 'onboarding' ? 'Save goals and continue' : 'Save goal changes'}
          onPress={onSave}
        />
      </ScrollView>
    </SafeAreaView>);
}

const styles = StyleSheet.create({
    safe: { flex: 1 },
    container: { flexGrow: 1, padding: 20, gap: 14, paddingBottom: 32 },
    formCard: { gap: 12 },
    previewCard: { flexDirection: 'row', alignItems: 'center', gap: 12 },
    previewIcon: {
        width: 46,
        height: 46,
        borderRadius: 8,
        alignItems: 'center',
        justifyContent: 'center',
    },
    previewCopy: { flex: 1, minWidth: 0 },
    previewTitle: { fontSize: 16, fontWeight: '900' },
    previewText: { marginTop: 2, lineHeight: 19 },
});
