import { Ionicons } from '@expo/vector-icons';
import { useRouter } from 'expo-router';
import React, { useState } from 'react';
import { ScrollView, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Card } from '@/src/components/Card';
import { Input } from '@/src/components/Input';
import { PrimaryButton } from '@/src/components/PrimaryButton';
import { ScreenHeader } from '@/src/components/ScreenHeader';
import { validateNewPasswordFields } from '@/src/services/validation/auth-form';
import { useAppState } from '@/src/state/app-state';
import { getThemeColors } from '@/src/theme/colors';

export function ChangePasswordScreen() {
    const router = useRouter();
    const { changePassword, isBusy, themeMode } = useAppState();
    const colors = getThemeColors(themeMode);
    const [currentPassword, setCurrentPassword] = useState('');
    const [newPassword, setNewPassword] = useState('');
    const [confirmPassword, setConfirmPassword] = useState('');
    const [error, setError] = useState(null);
    const [isDone, setIsDone] = useState(false);

    const edit = (setter) => (value) => {
        setter(value);
        if (error) {
            setError(null);
        }
    };

    const submit = async () => {
        const problem = validateNewPasswordFields({ currentPassword, newPassword, confirmPassword });
        if (problem) {
            setError(problem);
            return;
        }
        const result = await changePassword(currentPassword, newPassword);
        if (!result.ok) {
            setError(result.message);
            return;
        }
        setIsDone(true);
    };

    return (<SafeAreaView style={[styles.safe, { backgroundColor: colors.background }]}>
      <ScrollView contentContainerStyle={styles.container} keyboardShouldPersistTaps="handled">
        <ScreenHeader showBack backHref="/(app)/(tabs)/settings" icon="lock-closed-outline" title="Change password" subtitle="You stay signed in here. Other devices are signed out." />

        {isDone ? (
          <Card style={styles.card}>
            <View style={[styles.notice, { backgroundColor: `${colors.success}18`, borderColor: `${colors.success}55` }]}>
              <Ionicons name="checkmark-circle-outline" size={20} color={colors.success} />
              <Text style={[styles.noticeText, { color: colors.success }]}>
                Password changed. Any other device signed in to your account has been signed out.
              </Text>
            </View>
            <PrimaryButton icon="arrow-back-outline" title="Back to settings" onPress={() => router.back()} />
          </Card>
        ) : (
          <Card style={styles.card}>
            <Input icon="key-outline" label="Current password" value={currentPassword} placeholder="Current password" secureTextEntry textContentType="password" autoComplete="current-password" onChangeText={edit(setCurrentPassword)} />
            <Input icon="lock-closed-outline" label="New password" value={newPassword} placeholder="At least 6 characters" secureTextEntry textContentType="newPassword" autoComplete="new-password" onChangeText={edit(setNewPassword)} />
            <Input icon="lock-closed-outline" label="Confirm new password" value={confirmPassword} placeholder="Type it again" secureTextEntry textContentType="newPassword" autoComplete="new-password" onChangeText={edit(setConfirmPassword)} />

            {error ? (
              <View style={[styles.notice, { backgroundColor: `${colors.danger}18`, borderColor: `${colors.danger}55` }]}>
                <Ionicons name="alert-circle-outline" size={18} color={colors.danger} />
                <Text style={[styles.noticeText, { color: colors.danger }]}>{error}</Text>
              </View>
            ) : null}

            <PrimaryButton icon="save-outline" title={isBusy ? 'Saving...' : 'Change password'} onPress={submit} disabled={isBusy} />
          </Card>
        )}
      </ScrollView>
    </SafeAreaView>);
}

const styles = StyleSheet.create({
    safe: { flex: 1 },
    container: { padding: 20, gap: 14, paddingBottom: 40 },
    card: { gap: 14 },
    notice: {
        borderWidth: 1,
        borderRadius: 8,
        padding: 10,
        flexDirection: 'row',
        gap: 8,
        alignItems: 'center',
    },
    noticeText: { flex: 1, fontSize: 13, fontWeight: '700', lineHeight: 18 },
});
