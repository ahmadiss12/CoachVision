import { withdrawLiveAnalysis } from '../services/live-permission';
import { useFocusEffect, useRouter } from 'expo-router';
import React, { useCallback, useState } from 'react';
import {
    KeyboardAvoidingView,
    Modal,
    Platform,
    Pressable,
    ScrollView,
    StyleSheet,
    Switch,
    Text,
    View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Ionicons } from '@expo/vector-icons';
import { getBmiCategoryLabel } from '@/src/components/BmiGauge';
import { Card } from '@/src/components/Card';
import { FormNotice } from '@/src/components/FormNotice';
import { Input } from '@/src/components/Input';
import { PrimaryButton } from '@/src/components/PrimaryButton';
import { ScreenHeader } from '@/src/components/ScreenHeader';
import { TrainerDashboardCard } from '@/src/components/TrainerDashboardCard';
import { LEGAL_PAGES, openLegalPage } from '@/src/services/legal-pages';
import { planLabel } from '@/src/services/plan-access';
import { getDisplayName, useAppState } from '@/src/state/app-state';
import { usePlan } from '@/src/state/use-plan';
import { getThemeColors } from '@/src/theme/colors';
import { validateDisplayNameInput, DISPLAY_NAME_MAX } from '@/src/services/validation/auth-form';

/** "175 cm · 72 kg · BMI 23.5 (Normal)" */
function describeBodyData(profile) {
    if (!profile) {
        return 'Not set yet';
    }
    const category = getBmiCategoryLabel(profile.bmi ?? null);
    const bmi = profile.bmi ? ` · BMI ${profile.bmi}${category !== '--' ? ` (${category})` : ''}` : '';
    const measurements = [
        profile.heightCm && `${profile.heightCm} cm`,
        profile.weightKg && `${profile.weightKg} kg`,
        profile.bodyFatPercent != null && `${profile.bodyFatPercent}% body fat`,
    ].filter(Boolean);
    return measurements.length ? measurements.join(' · ') + bmi : 'No measurements yet';
}

function describeSessions(count) {
    return count === 1 ? '1 session' : `${count} sessions`;
}

export function SettingsScreen() {
    const router = useRouter();
    const {
        authUser,
        deleteAccount,
        sessionCount,
        isBusy,
        logout,
        profile,
        themeMode,
        toggleThemeMode,
        updateDisplayName,
        userRole,
        loadEntitlements,
    } = useAppState();
    const { plan, earlyAccess } = usePlan();
    // The plan shown here must be current: an admin may have just changed it.
    useFocusEffect(
        useCallback(() => {
            loadEntitlements();
            // eslint-disable-next-line react-hooks/exhaustive-deps
        }, []),
    );
    const canUseWebDashboard = userRole === 'trainer' || userRole === 'admin';
    // Body data, progress, goals and history only exist for people who train.
    const isAthlete = userRole === 'client';
    const colors = getThemeColors(themeMode);
    const displayName = getDisplayName(authUser);
    const [consentNotice, setConsentNotice] = useState('');
    const [isNameOpen, setIsNameOpen] = useState(false);
    const [nameDraft, setNameDraft] = useState('');
    const [nameError, setNameError] = useState(null);
    const [nameServerError, setNameServerError] = useState(null);
    const [isSavingName, setIsSavingName] = useState(false);
    const [isDeleteOpen, setIsDeleteOpen] = useState(false);
    const [deletePassword, setDeletePassword] = useState('');
    const [deleteError, setDeleteError] = useState(null);

    const openNameSheet = () => {
        setNameDraft(String(authUser?.display_name ?? '').trim());
        setNameError(null);
        setNameServerError(null);
        setIsNameOpen(true);
    };

    const closeNameSheet = () => {
        if (isSavingName) {
            return;
        }
        setIsNameOpen(false);
    };

    const saveName = async () => {
        const problem = validateDisplayNameInput(nameDraft);
        setNameError(problem);
        setNameServerError(null);
        if (problem) {
            return;
        }
        setIsSavingName(true);
        const result = await updateDisplayName(nameDraft);
        setIsSavingName(false);
        if (result.ok) {
            setIsNameOpen(false);
            return;
        }
        setNameServerError(result.message);
    };

    const openDeleteSheet = () => {
        setDeletePassword('');
        setDeleteError(null);
        setIsDeleteOpen(true);
    };

    const closeDeleteSheet = () => {
        if (isBusy) {
            return;
        }
        setIsDeleteOpen(false);
        setDeletePassword('');
        setDeleteError(null);
    };

    const confirmDelete = async () => {
        setDeleteError(null);
        const result = await deleteAccount(deletePassword);
        if (result?.ok) {
            // Clearing auth state makes AppLayout redirect to the auth stack,
            // so unmounting this modal first avoids a flash of the sheet.
            setIsDeleteOpen(false);
            setDeletePassword('');
            return;
        }
        setDeleteError(result?.message || 'Could not delete the account.');
    };
    return (<SafeAreaView edges={['top', 'left', 'right']} style={[styles.safe, { backgroundColor: colors.background }]}>
      <ScrollView contentContainerStyle={styles.container} showsVerticalScrollIndicator={false}>
        <ScreenHeader icon="options-outline" title="Settings" subtitle="Account, profile, and app preferences." />

        <Pressable
          accessibilityRole="button"
          accessibilityHint="Opens your profile"
          style={({ pressed }) => [styles.profileHeader, { backgroundColor: colors.surface, borderColor: colors.border, opacity: pressed ? 0.86 : 1 }]}
          onPress={() => router.push('/(app)/(tabs)/profile')}
        >
          <View style={[styles.profileIcon, { backgroundColor: colors.surfaceAlt, borderColor: colors.border }]}>
            <Ionicons name="person" size={28} color={colors.brandAlt} aria-hidden />
          </View>
          <View style={styles.profileInfo}>
            <Text style={[styles.profileName, { color: colors.textPrimary }]}>{displayName}</Text>
            <Text style={[styles.profileEmail, { color: colors.textSecondary }]}>
              {authUser?.email ?? 'Not signed in'}
            </Text>
          </View>
          <Ionicons name="chevron-forward" size={18} color={colors.textSecondary} aria-hidden />
        </Pressable>

        <Card style={styles.listCard}>
          <SettingRow
            icon="ribbon-outline"
            label={`Plan: ${planLabel(plan)}`}
            value={earlyAccess ? 'Early access: every feature is free for now' : 'See what each plan includes'}
            onPress={() => router.push('/(app)/plans')}
            colors={colors}
            isLast
          />
        </Card>

        <Card style={styles.listCard}>
          <SettingRow icon="person-outline" label="Name" value={displayName} onPress={openNameSheet} colors={colors}/>
          <SettingRow icon="lock-closed-outline" label="Change password" value="You stay signed in on this phone" onPress={() => router.push('/(app)/change-password')} colors={colors} isLast/>
        </Card>

        {isAthlete ? (
          <Card style={styles.listCard}>
            <SettingRow icon="create-outline" label="Edit body data" value={describeBodyData(profile)} onPress={() => router.push('/(app)/profile-edit')} colors={colors}/>
            <SettingRow icon="analytics-outline" label="Body progress tracker" value="Weight and body fat logs" onPress={() => router.push('/(app)/body-progress')} colors={colors}/>
            <SettingRow icon="flag-outline" label="Goal settings" value="Weight, body fat, weekly sessions" onPress={() => router.push('/(app)/goals')} colors={colors}/>
            <SettingRow icon="time-outline" label="Workout history" value={describeSessions(sessionCount)} onPress={() => router.push('/(app)/history')} colors={colors} isLast/>
          </Card>
        ) : null}

        <Card style={styles.preferenceCard}>
          <View style={styles.preferenceRow}>
            <View style={styles.preferenceIconText}>
              <View style={[styles.preferenceIcon, { backgroundColor: colors.surfaceAlt }]}>
                <Ionicons name={themeMode === 'light' ? 'sunny-outline' : 'moon-outline'} size={20} color={colors.brandAlt} aria-hidden />
              </View>
              <View style={styles.preferenceCopy}>
                <Text style={[styles.rowLabel, { color: colors.textPrimary }]}>Light mode</Text>
                <Text style={[styles.rowValue, { color: colors.textSecondary }]}>Switch app theme</Text>
              </View>
            </View>
            <Switch
              accessibilityLabel="Light mode"
              aria-label="Light mode"
              value={themeMode === 'light'}
              onValueChange={toggleThemeMode}
              thumbColor={themeMode === 'light' ? colors.brandAlt : '#f4f3f4'}
              trackColor={{ false: '#6B7280', true: '#99F6E4' }}
            />
          </View>
        </Card>

        <Card style={styles.listCard}>
          {isAthlete && <SettingRow icon="videocam-off-outline" label="Withdraw live analysis consent"
            value={consentNotice || 'Ask again before the next camera workout on this device'}
            onPress={async () => setConsentNotice(await withdrawLiveAnalysis(authUser?.id)
                ? 'Consent withdrawn. You will be asked next time.'
                : 'Could not save. Please try again.')} colors={colors}/>}
          <SettingRow icon="shield-checkmark-outline" label="Privacy policy" value="What we collect and how to delete it" onPress={() => openLegalPage(LEGAL_PAGES.privacy)} colors={colors}/>
          <SettingRow icon="document-text-outline" label="Terms of service" value="Using CoachVision, subscriptions and refunds" onPress={() => openLegalPage(LEGAL_PAGES.terms)} colors={colors} isLast/>
        </Card>

        {canUseWebDashboard ? <TrainerDashboardCard /> : null}

        <PrimaryButton icon="log-out-outline" title="Log out" variant="secondary" onPress={logout}/>

        <Card style={[styles.dangerCard, { borderColor: colors.danger }]}>
          <View style={styles.dangerHeader}>
            <Ionicons name="warning-outline" size={18} color={colors.danger} aria-hidden />
            <Text accessibilityRole="header" style={[styles.dangerTitle, { color: colors.danger }]}>Danger zone</Text>
          </View>
          <Text style={[styles.dangerCopy, { color: colors.textSecondary }]}>
            Deleting your account permanently removes your profile, workout history,
            body measurements, and coaching links. This cannot be undone.
          </Text>
          <Pressable
            accessibilityRole="button"
            accessibilityLabel="Delete my account"
            onPress={openDeleteSheet}
            style={({ pressed }) => [
                styles.deleteButton,
                { borderColor: colors.danger, opacity: pressed ? 0.82 : 1 },
            ]}
          >
            <Ionicons name="trash-outline" size={18} color={colors.danger} aria-hidden />
            <Text style={[styles.deleteButtonText, { color: colors.danger }]}>
              Delete my account
            </Text>
          </Pressable>
        </Card>
      </ScrollView>

      <Modal
        visible={isNameOpen}
        aria-label="Change your name"
        transparent
        animationType="fade"
        onRequestClose={closeNameSheet}
      >
        <KeyboardAvoidingView
          behavior={Platform.OS === 'ios' ? 'padding' : undefined}
          style={styles.modalBackdrop}
        >
          <View
            accessibilityViewIsModal
            style={[styles.modalCard, { backgroundColor: colors.surface, borderColor: colors.border }]}
          >
            <Text accessibilityRole="header" style={[styles.modalTitle, { color: colors.textPrimary }]}>
              Change your name
            </Text>
            <Text style={[styles.dangerCopy, { color: colors.textSecondary }]}>
              This is how CoachVision greets you and how your coach sees you.
            </Text>
            <Input
              label="Your name"
              value={nameDraft}
              onChangeText={(text) => {
                  setNameDraft(text);
                  setNameError(null);
                  setNameServerError(null);
              }}
              placeholder="e.g. Lina Haddad"
              icon="person-outline"
              autoCapitalize="words"
              autoComplete="name"
              textContentType="name"
              maxLength={DISPLAY_NAME_MAX}
              editable={!isSavingName}
              error={nameError}
              onSubmitEditing={saveName}
            />
            <FormNotice message={nameServerError} />
            <View style={styles.modalActions}>
              <PrimaryButton
                title="Cancel"
                variant="secondary"
                onPress={closeNameSheet}
                disabled={isSavingName}
                style={styles.modalAction}
              />
              <PrimaryButton
                title={isSavingName ? 'Saving...' : 'Save name'}
                accessibilityLabel="Save name"
                icon="checkmark-outline"
                onPress={saveName}
                busy={isSavingName}
                style={styles.modalAction}
              />
            </View>
          </View>
        </KeyboardAvoidingView>
      </Modal>

      <Modal
        visible={isDeleteOpen}
        aria-label="Delete account?"
        transparent
        animationType="fade"
        onRequestClose={closeDeleteSheet}
      >
        <KeyboardAvoidingView
          behavior={Platform.OS === 'ios' ? 'padding' : undefined}
          style={styles.modalBackdrop}
        >
          <View
            accessibilityViewIsModal
            style={[styles.modalCard, { backgroundColor: colors.surface, borderColor: colors.border }]}
          >
            <View style={styles.dangerHeader}>
              <Ionicons name="alert-circle-outline" size={22} color={colors.danger} aria-hidden />
              <Text accessibilityRole="header" style={[styles.modalTitle, { color: colors.textPrimary }]}>
                Delete account?
              </Text>
            </View>

            <Text style={[styles.dangerCopy, { color: colors.textSecondary }]}>
              This permanently deletes {authUser?.email ?? 'your account'} and all
              associated data. It cannot be undone.
            </Text>

            <Input
              label="Confirm your password"
              value={deletePassword}
              onChangeText={(text) => {
                  setDeletePassword(text);
                  if (deleteError) {
                      setDeleteError(null);
                  }
              }}
              placeholder="Current password"
              secureTextEntry
              icon="lock-closed-outline"
              editable={!isBusy}
              textContentType="password"
            />

            <FormNotice message={deleteError} />

            <View style={styles.modalActions}>
              <PrimaryButton
                title="Cancel"
                variant="secondary"
                onPress={closeDeleteSheet}
                disabled={isBusy}
                style={styles.modalAction}
              />
              <PrimaryButton
                title={isBusy ? 'Deleting...' : 'Delete forever'}
                accessibilityLabel="Delete forever"
                variant="danger"
                icon="trash-outline"
                onPress={confirmDelete}
                busy={isBusy}
                disabled={deletePassword.length === 0}
                style={styles.modalAction}
              />
            </View>
          </View>
        </KeyboardAvoidingView>
      </Modal>
    </SafeAreaView>);
}

function SettingRow({ icon, label, value, onPress, colors, isLast = false }) {
    return (<Pressable
      accessibilityRole="button"
      onPress={onPress}
      style={({ pressed }) => [styles.row, { borderBottomColor: isLast ? 'transparent' : colors.border }, pressed && styles.rowPressed]}
    >
      <View style={[styles.rowIcon, { backgroundColor: colors.surfaceAlt }]}>
        <Ionicons name={icon} size={18} color={colors.brandAlt} aria-hidden />
      </View>
      <View style={styles.rowCopy}>
        <Text style={[styles.rowLabel, { color: colors.textPrimary }]}>{label}</Text>
        <Text style={[styles.rowValue, { color: colors.textSecondary }]}>{value}</Text>
      </View>
      <Ionicons name="chevron-forward" size={18} color={colors.textSecondary} aria-hidden />
    </Pressable>);
}

const styles = StyleSheet.create({
    safe: { flex: 1 },
    container: { padding: 20, gap: 14, paddingBottom: 32 },
    profileHeader: {
        borderWidth: 1,
        borderRadius: 8,
        padding: 14,
        flexDirection: 'row',
        alignItems: 'center',
        gap: 12,
    },
    profileIcon: {
        width: 52,
        height: 52,
        borderRadius: 8,
        alignItems: 'center',
        justifyContent: 'center',
        borderWidth: 1,
    },
    profileInfo: { flex: 1, minWidth: 0 },
    profileName: { fontSize: 17, fontWeight: '900' },
    profileEmail: { fontSize: 13, marginTop: 2, fontWeight: '700' },
    listCard: { paddingVertical: 0, paddingHorizontal: 0, overflow: 'hidden' },
    preferenceCard: { paddingVertical: 12 },
    preferenceRow: {
        minHeight: 52,
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'space-between',
        gap: 12,
    },
    preferenceIconText: { flex: 1, flexDirection: 'row', alignItems: 'center', gap: 12 },
    preferenceIcon: {
        width: 42,
        height: 42,
        borderRadius: 8,
        alignItems: 'center',
        justifyContent: 'center',
    },
    preferenceCopy: { flex: 1, minWidth: 0 },
    row: {
        paddingHorizontal: 14,
        paddingVertical: 12,
        borderBottomWidth: StyleSheet.hairlineWidth,
        flexDirection: 'row',
        gap: 12,
        alignItems: 'center',
    },
    rowPressed: { opacity: 0.8 },
    rowIcon: {
        width: 38,
        height: 38,
        borderRadius: 8,
        alignItems: 'center',
        justifyContent: 'center',
    },
    rowCopy: { flex: 1, minWidth: 0 },
    rowLabel: { fontSize: 15, fontWeight: '900' },
    rowValue: { fontSize: 13, marginTop: 2, fontWeight: '700' },
    dangerCard: { gap: 10, borderWidth: 1 },
    dangerHeader: { flexDirection: 'row', alignItems: 'center', gap: 8 },
    dangerTitle: { fontSize: 15, fontWeight: '900' },
    dangerCopy: { fontSize: 13, lineHeight: 19, fontWeight: '600' },
    deleteButton: {
        minHeight: 48,
        borderRadius: 8,
        borderWidth: 1,
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'center',
        gap: 8,
    },
    deleteButtonText: { fontSize: 15, fontWeight: '800' },
    modalBackdrop: {
        flex: 1,
        backgroundColor: 'rgba(0, 0, 0, 0.6)',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 20,
    },
    modalCard: {
        width: '100%',
        maxWidth: 420,
        borderRadius: 12,
        borderWidth: 1,
        padding: 18,
        gap: 14,
    },
    modalTitle: { fontSize: 18, fontWeight: '900' },
    // Stacked so neither label is cut off on narrow phones; the destructive action sits on top.
    modalActions: { flexDirection: 'column-reverse', gap: 10 },
    modalAction: { alignSelf: 'stretch' },
});
