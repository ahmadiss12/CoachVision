import DateTimePicker, { DateTimePickerAndroid } from '@react-native-community/datetimepicker';
import { Ionicons } from '@expo/vector-icons';
import { useRouter } from 'expo-router';
import React, { createElement, useMemo, useState } from 'react';
import { Modal, Platform, Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { BmiGauge, getBmiCategoryLabel } from '@/src/components/BmiGauge';
import { Card } from '@/src/components/Card';
import { Input } from '@/src/components/Input';
import { PrimaryButton } from '@/src/components/PrimaryButton';
import { ScreenHeader } from '@/src/components/ScreenHeader';
import { formatBirthDate } from '@/src/services/format';
import { useAppState } from '@/src/state/app-state';
import { getThemeColors } from '@/src/theme/colors';

function toNumber(text) {
    const value = Number(text);
    return Number.isFinite(value) ? value : 0;
}

function parseYmdToDate(ymd) {
    const parts = ymd.split('-').map(Number);
    const y = parts[0];
    const m = parts[1];
    const d = parts[2];
    if (!y || !m || !d)
        return new Date(2000, 0, 1);
    return new Date(y, m - 1, d);
}

// Where the date picker opens when nothing is chosen yet; never saved on its own.
const PICKER_START_DATE = new Date(2000, 0, 1);

function formatYmd(d) {
    const y = d.getFullYear();
    const m = String(d.getMonth() + 1).padStart(2, '0');
    const day = String(d.getDate()).padStart(2, '0');
    return `${y}-${m}-${day}`;
}

export function ProfileFormScreen({ mode }) {
    const router = useRouter();
    const { profile, goals, saveProfile, themeMode } = useAppState();
    const colors = getThemeColors(themeMode);
    // No pre-filled birth date: a default would be saved as if the person had entered it.
    const [dobDate, setDobDate] = useState(() => profile?.dateOfBirth ? parseYmdToDate(profile.dateOfBirth) : null);
    const [iosPickerVisible, setIosPickerVisible] = useState(false);
    const [heightCm, setHeightCm] = useState(profile?.heightCm ? String(profile.heightCm) : '');
    const [weightKg, setWeightKg] = useState(profile?.weightKg ? String(profile.weightKg) : '');
    const [bodyFatPercent, setBodyFatPercent] = useState(profile?.bodyFatPercent ? String(profile.bodyFatPercent) : '');
    const [formError, setFormError] = useState(null);
    const [fieldErrors, setFieldErrors] = useState({});
    const bmiPreview = useMemo(() => {
        const h = toNumber(heightCm);
        const w = toNumber(weightKg);
        if (!h || !w)
            return '--';
        const meters = h / 100;
        const bmi = w / (meters * meters);
        if (!Number.isFinite(bmi))
            return '--';
        return bmi.toFixed(1);
    }, [heightCm, weightKg]);
    const bmiNumber = bmiPreview === '--' ? null : Number(bmiPreview);
    const bmiCategory = getBmiCategoryLabel(bmiNumber);
    const maximumDob = useMemo(() => new Date(), []);

    const openDobPicker = () => {
        if (Platform.OS === 'android') {
            DateTimePickerAndroid.open({
                value: dobDate ?? PICKER_START_DATE,
                mode: 'date',
                maximumDate: maximumDob,
                onChange: (_event, date) => {
                    if (date) {
                        setDobDate(date);
                    }
                },
            });
            return;
        }
        if (Platform.OS === 'ios') {
            setIosPickerVisible(true);
        }
    };

    const handleSave = () => {
        const parsedHeight = toNumber(heightCm);
        const parsedWeight = toNumber(weightKg);
        const parsedBodyFat = toNumber(bodyFatPercent);
        // Every field is required: empty values must never be replaced by made-up ones.
        const errors = {};
        if (!dobDate || Number.isNaN(dobDate.getTime())) {
            errors.dob = 'Choose your date of birth.';
        }
        if (!heightCm.trim()) {
            errors.height = 'Enter your height in cm.';
        }
        else if (parsedHeight < 80 || parsedHeight > 260) {
            errors.height = 'Height should be between 80 and 260 cm.';
        }
        if (!weightKg.trim()) {
            errors.weight = 'Enter your weight in kg.';
        }
        else if (parsedWeight < 20 || parsedWeight > 400) {
            errors.weight = 'Weight should be between 20 and 400 kg.';
        }
        if (!bodyFatPercent.trim()) {
            errors.bodyFat = 'Enter your body fat %. A rough guess is fine.';
        }
        else if (parsedBodyFat < 1 || parsedBodyFat > 70) {
            errors.bodyFat = 'Body fat should be between 1% and 70%.';
        }
        setFieldErrors(errors);
        if (Object.keys(errors).length > 0) {
            setFormError('Fix the highlighted fields to continue.');
            return;
        }
        setFormError(null);
        saveProfile({
            dateOfBirth: formatYmd(dobDate),
            heightCm: parsedHeight,
            weightKg: parsedWeight,
            bodyFatPercent: parsedBodyFat,
        });
        // AppLayout redirects to goals as soon as the profile is saved.
        if (mode !== 'onboarding') {
            router.back();
        } else if (goals) {
            router.replace('/(app)/(tabs)');
        }
    };

    return (<SafeAreaView style={[styles.safe, { backgroundColor: colors.background }]}>
      <ScrollView contentContainerStyle={styles.container} keyboardShouldPersistTaps="handled" showsVerticalScrollIndicator={false}>
        <ScreenHeader
          showBack={mode !== 'onboarding'}
          icon="person-circle-outline"
          title={mode === 'onboarding' ? 'Complete profile' : 'Edit body profile'}
          subtitle={mode === 'onboarding'
            ? 'Used to tailor your workouts and daily check-ins.'
            : 'Update your latest measurements at any time.'}
        />

        <Card style={styles.formCard}>
          <View style={styles.dobBlock}>
            <Text style={[styles.dobLabel, { color: colors.textSecondary }]}>Date of birth</Text>
            {Platform.OS === 'web' ? (
              createElement('input', {
                  type: 'date',
                  value: dobDate ? formatYmd(dobDate) : '',
                  max: formatYmd(maximumDob),
                  'aria-label': 'Date of birth',
                  'aria-invalid': fieldErrors.dob ? 'true' : undefined,
                  onChange: (e) => {
                      const v = e.currentTarget.value;
                      if (v) {
                          const [y, m, d] = v.split('-').map(Number);
                          if (y && m && d)
                              setDobDate(new Date(y, m - 1, d));
                      }
                  },
                  style: {
                      width: '100%',
                      height: 48,
                      borderRadius: 8,
                      borderWidth: 1,
                      borderStyle: 'solid',
                      borderColor: fieldErrors.dob ? colors.danger : colors.fieldBorder,
                      backgroundColor: colors.surface,
                      color: colors.textPrimary,
                      paddingLeft: 14,
                      paddingRight: 14,
                      fontSize: 16,
                      boxSizing: 'border-box',
                  },
              })
            ) : (<Pressable onPress={openDobPicker} accessibilityRole="button" accessibilityLabel={dobDate ? `Date of birth, ${formatBirthDate(dobDate)}` : 'Choose your date of birth'} style={({ pressed }) => [
                    styles.dobField,
                    {
                        borderColor: fieldErrors.dob ? colors.danger : colors.fieldBorder,
                        backgroundColor: colors.surface,
                        opacity: pressed ? 0.9 : 1,
                    },
                ]}>
                <Ionicons name="calendar-outline" size={18} color={colors.brandAlt} aria-hidden />
                <Text style={[styles.dobValue, { color: dobDate ? colors.textPrimary : colors.textSecondary }]}>{dobDate ? formatBirthDate(dobDate) : 'Choose a date'}</Text>
                <Ionicons name="chevron-down" size={18} color={colors.textSecondary} aria-hidden />
              </Pressable>)}
            {fieldErrors.dob ? <Text style={[styles.fieldError, { color: colors.danger }]}>{fieldErrors.dob}</Text> : null}
          </View>

          <Input icon="resize-outline" label="Height (cm)" value={heightCm} keyboardType="numeric" placeholder="e.g. 175" onChangeText={setHeightCm} error={fieldErrors.height}/>
          <Input icon="scale-outline" label="Weight (kg)" value={weightKg} keyboardType="numeric" placeholder="e.g. 72" onChangeText={setWeightKg} error={fieldErrors.weight}/>
          <Input icon="water-outline" label="Body fat (%)" value={bodyFatPercent} keyboardType="numeric" placeholder="e.g. 18" onChangeText={setBodyFatPercent} error={fieldErrors.bodyFat} hint="Not sure? A rough guess is fine. You can change it later."/>
        </Card>

        {Platform.OS === 'ios' ? (<Modal animationType="slide" transparent visible={iosPickerVisible} onRequestClose={() => setIosPickerVisible(false)}>
            {/* The backdrop and sheet wrappers are not accessibility elements, so
                VoiceOver can reach the picker wheels inside instead of stopping at a big button. */}
            <Pressable style={styles.modalBackdrop} onPress={() => setIosPickerVisible(false)} accessible={false} importantForAccessibility="no">
              <Pressable style={[styles.modalSheet, { backgroundColor: colors.surface }]} onPress={(e) => e.stopPropagation()} accessible={false} accessibilityViewIsModal>
                <View style={[styles.modalHeader, { borderBottomColor: colors.border }]}>
                  <Pressable accessibilityRole="button" accessibilityLabel="Cancel" onPress={() => setIosPickerVisible(false)} style={styles.modalButton}>
                    <Text style={[styles.modalAction, { color: colors.textSecondary }]}>Cancel</Text>
                  </Pressable>
                  <Text accessibilityRole="header" style={[styles.modalTitle, { color: colors.textPrimary }]}>Date of birth</Text>
                  <Pressable accessibilityRole="button" accessibilityLabel="Done" onPress={() => { setDobDate((current) => current ?? PICKER_START_DATE); setIosPickerVisible(false); }} style={styles.modalButton}>
                    <Text style={[styles.modalAction, { color: colors.brandAlt, fontWeight: '700' }]}>Done</Text>
                  </Pressable>
                </View>
                <DateTimePicker
                  value={dobDate ?? PICKER_START_DATE}
                  mode="date"
                  display="spinner"
                  themeVariant={themeMode === 'dark' ? 'dark' : 'light'}
                  maximumDate={maximumDob}
                  onChange={(_, date) => {
                      if (date)
                          setDobDate(date);
                  }}
                />
              </Pressable>
            </Pressable>
          </Modal>) : null}

        <View style={[
            styles.bmiBox,
            { borderColor: colors.border, backgroundColor: colors.surface },
        ]}>
          <View style={styles.bmiHeader}>
            <Ionicons name="speedometer-outline" size={18} color={colors.brandAlt} />
            <Text style={[styles.bmiLabel, { color: colors.textSecondary }]}>BMI preview</Text>
          </View>
          <Text style={[styles.bmiValue, { color: colors.textPrimary }]}>{bmiPreview}</Text>
          <Text style={[styles.bmiCategory, { color: colors.textSecondary }]}>Category: {bmiCategory}</Text>
          <BmiGauge bmi={bmiNumber}/>
        </View>

        {formError ? <Text style={[styles.errorText, { color: colors.danger }]}>{formError}</Text> : null}

        <PrimaryButton icon="checkmark-circle-outline" title={mode === 'onboarding' ? 'Save and continue' : 'Save changes'} onPress={handleSave} disabled={false}/>
      </ScrollView>
    </SafeAreaView>);
}

const styles = StyleSheet.create({
    safe: { flex: 1 },
    container: { padding: 20, gap: 14, paddingBottom: 32 },
    formCard: { gap: 12 },
    bmiBox: {
        marginTop: 4,
        borderWidth: 1,
        borderRadius: 8,
        padding: 12,
    },
    bmiHeader: { flexDirection: 'row', alignItems: 'center', gap: 8 },
    bmiLabel: { fontSize: 12, textTransform: 'uppercase', fontWeight: '900' },
    bmiValue: { fontSize: 30, fontWeight: '900', marginTop: 6 },
    bmiCategory: { marginTop: 4, marginBottom: 4 },
    errorText: { fontSize: 13, fontWeight: '700' },
    fieldError: { fontSize: 13, fontWeight: '600', lineHeight: 18 },
    dobBlock: { gap: 8 },
    dobLabel: { fontSize: 13, fontWeight: '700' },
    dobField: {
        minHeight: 48,
        borderWidth: 1,
        borderRadius: 8,
        paddingHorizontal: 14,
        paddingVertical: 12,
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'space-between',
        gap: 12,
    },
    dobValue: { fontSize: 16, fontWeight: '700', flex: 1 },
    modalBackdrop: {
        flex: 1,
        justifyContent: 'flex-end',
        backgroundColor: 'rgba(0,0,0,0.45)',
    },
    modalSheet: {
        borderTopLeftRadius: 16,
        borderTopRightRadius: 16,
        paddingBottom: 24,
        overflow: 'hidden',
    },
    modalHeader: {
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'space-between',
        paddingHorizontal: 16,
        paddingVertical: 12,
        borderBottomWidth: StyleSheet.hairlineWidth,
    },
    modalTitle: { fontSize: 16, fontWeight: '700' },
    modalAction: { fontSize: 16 },
    modalButton: { minHeight: 44, minWidth: 44, justifyContent: 'center', paddingHorizontal: 4 },
});
