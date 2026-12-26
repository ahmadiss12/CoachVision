import { useRouter } from 'expo-router';
import React, { useState } from 'react';
import { ScrollView, StyleSheet } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Card } from '@/src/components/Card';
import { FormErrorSummary, FormNotice } from '@/src/components/FormNotice';
import { Input } from '@/src/components/Input';
import { PrimaryButton } from '@/src/components/PrimaryButton';
import { ScreenHeader } from '@/src/components/ScreenHeader';
import { describeFieldErrors, getNewPasswordErrors, withoutFieldError } from '@/src/services/validation/auth-form';
import { useAppState } from '@/src/state/app-state';
import { getThemeColors } from '@/src/theme/colors';

export function ChangePasswordScreen() {
    const router = useRouter();
    const { changePassword, isBusy, themeMode } = useAppState();
    const colors = getThemeColors(themeMode);
    const [currentPassword, setCurrentPassword] = useState('');
    const [newPassword, setNewPassword] = useState('');
    const [confirmPassword, setConfirmPassword] = useState('');
    const [fieldErrors, setFieldErrors] = useState({});
    const [serverError, setServerError] = useState(null);
    const [isDone, setIsDone] = useState(false);

    const edit = (field, setter) => (value) => {
        setter(value);
        setFieldErrors((current) => withoutFieldError(current, field));
        setServerError(null);
    };

    const submit = async () => {
        setServerError(null);
        const errors = getNewPasswordErrors({ currentPassword, newPassword, confirmPassword });
        setFieldErrors(errors);
        if (Object.keys(errors).length > 0) {
            return;
        }
        const result = await changePassword(currentPassword, newPassword);
        if (!result.ok) {
            if (result.field) {
                // A wrong current password belongs under that field.
                setFieldErrors({ [result.field]: result.message });
            } else {
                setServerError(result.message);
            }
            return;
        }
        setIsDone(true);
    };

    return (<SafeAreaView style={[styles.safe, { backgroundColor: colors.background }]}>
      <ScrollView automaticallyAdjustKeyboardInsets contentContainerStyle={styles.container} keyboardShouldPersistTaps="handled">
        <ScreenHeader showBack backHref="/(app)/(tabs)/settings" title="Change password" subtitle="You stay signed in here. Other devices are signed out." />

        {isDone ? (
          <Card style={styles.card}>
            <FormNotice tone="success" message="Password changed. Any other device signed in to your account has been signed out." />
            <PrimaryButton icon="arrow-back-outline" title="Back to settings" onPress={() => router.back()} />
          </Card>
        ) : (
          <Card style={styles.card}>
            <Input icon="key-outline" label="Current password" value={currentPassword} placeholder="Current password" secureTextEntry textContentType="password" autoComplete="current-password" onChangeText={edit('currentPassword', setCurrentPassword)} error={fieldErrors.currentPassword} />
            <Input icon="lock-closed-outline" label="New password" value={newPassword} placeholder="At least 6 characters" secureTextEntry textContentType="newPassword" autoComplete="new-password" onChangeText={edit('newPassword', setNewPassword)} error={fieldErrors.newPassword} />
            <Input icon="lock-closed-outline" label="Confirm new password" value={confirmPassword} placeholder="Type it again" secureTextEntry textContentType="newPassword" autoComplete="new-password" onChangeText={edit('confirmPassword', setConfirmPassword)} error={fieldErrors.confirmPassword} />

            <FormNotice message={serverError} />

            <FormErrorSummary message={describeFieldErrors(fieldErrors)} />

            <PrimaryButton icon="save-outline" title={isBusy ? 'Saving...' : 'Change password'} accessibilityLabel="Change password" onPress={submit} busy={isBusy} />
          </Card>
        )}
      </ScrollView>
    </SafeAreaView>);
}

const styles = StyleSheet.create({
    safe: { flex: 1 },
    container: { padding: 20, gap: 14, paddingBottom: 40 },
    card: { gap: 14 },
});
