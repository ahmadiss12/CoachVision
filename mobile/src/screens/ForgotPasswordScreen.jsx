import { Ionicons } from '@expo/vector-icons';
import { useLocalSearchParams, useRouter } from 'expo-router';
import React, { useEffect, useState } from 'react';
import { Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Card } from '@/src/components/Card';
import { FormErrorSummary, FormNotice } from '@/src/components/FormNotice';
import { Input } from '@/src/components/Input';
import { PrimaryButton } from '@/src/components/PrimaryButton';
import { requestPasswordReset, resetPassword } from '@/src/services/api/auth';
import {
    describeFieldErrors,
    getForgotEmailErrors,
    getResetErrors,
    withoutFieldError,
} from '@/src/services/validation/auth-form';
import { useAppState } from '@/src/state/app-state';
import { getThemeColors } from '@/src/theme/colors';

const RESEND_SECONDS = 60;

export function ForgotPasswordScreen() {
    const router = useRouter();
    const params = useLocalSearchParams();
    const { themeMode } = useAppState();
    const colors = getThemeColors(themeMode);
    const [step, setStep] = useState('email'); // email | code
    const [email, setEmail] = useState(params?.email ? String(params.email) : '');
    const [code, setCode] = useState('');
    const [newPassword, setNewPassword] = useState('');
    const [confirmPassword, setConfirmPassword] = useState('');
    const [error, setError] = useState(null);
    const [fieldErrors, setFieldErrors] = useState({});
    const [info, setInfo] = useState(null);
    const [isBusy, setIsBusy] = useState(false);
    const [resendIn, setResendIn] = useState(0);

    useEffect(() => {
        if (resendIn <= 0) {
            return undefined;
        }
        const timer = setTimeout(() => setResendIn((value) => value - 1), 1000);
        return () => clearTimeout(timer);
    }, [resendIn]);

    const edit = (field, setter) => (value) => {
        setter(value);
        setFieldErrors((current) => withoutFieldError(current, field));
        if (error) {
            setError(null);
        }
    };

    const sendCode = async () => {
        const errors = getForgotEmailErrors({ email });
        setFieldErrors(errors);
        if (Object.keys(errors).length > 0) {
            setStep('email');
            return;
        }
        setIsBusy(true);
        setError(null);
        try {
            const reply = await requestPasswordReset(email.trim());
            setInfo(reply);
            setStep('code');
            setResendIn(RESEND_SECONDS);
        } catch (err) {
            setError(err?.message || 'Could not send the code. Check your connection.');
        } finally {
            setIsBusy(false);
        }
    };

    const submitReset = async () => {
        const errors = getResetErrors({ code, newPassword, confirmPassword });
        setFieldErrors(errors);
        if (Object.keys(errors).length > 0) {
            return;
        }
        setIsBusy(true);
        setError(null);
        try {
            await resetPassword({ email: email.trim(), code: code.trim(), newPassword });
            router.replace({ pathname: '/(auth)/login', params: { email: email.trim(), reset: '1' } });
        } catch (err) {
            setError(err?.message || 'Could not reset the password. Check your connection.');
        } finally {
            setIsBusy(false);
        }
    };

    return (<SafeAreaView style={[styles.safe, { backgroundColor: colors.background }]}>
      <ScrollView automaticallyAdjustKeyboardInsets contentContainerStyle={styles.container} keyboardShouldPersistTaps="handled">
        <View style={styles.header}>
          <View style={[styles.iconMark, { backgroundColor: colors.surface, borderColor: colors.border }]}>
            <Ionicons name="key-outline" size={30} color={colors.brandAlt} />
          </View>
          <Text accessibilityRole="header" style={[styles.title, { color: colors.textPrimary }]}>Forgot password</Text>
          <Text style={[styles.subtitle, { color: colors.textSecondary }]}>
            {step === 'email'
              ? "Enter your account's email. We'll send you a 6-digit code."
              : 'Enter the code from the email and choose a new password.'}
          </Text>
        </View>

        <Card style={styles.formCard}>
          {step === 'email' ? (
            <Input icon="mail-outline" label="Email" value={email} placeholder="you@example.com" keyboardType="email-address" textContentType="emailAddress" onChangeText={edit('email', setEmail)} error={fieldErrors.email} />
          ) : (
            <>
              <FormNotice tone="info" icon="mail-unread-outline" message={info ? `${info} It expires in 15 minutes. Check your spam folder too.` : null} />
              <Input icon="keypad-outline" label="6-digit code" value={code} placeholder="123456" keyboardType="number-pad" maxLength={6} textContentType="oneTimeCode" autoComplete="one-time-code" onChangeText={edit('code', setCode)} error={fieldErrors.code} />
              <Input icon="lock-closed-outline" label="New password" value={newPassword} placeholder="At least 6 characters" secureTextEntry textContentType="newPassword" autoComplete="new-password" onChangeText={edit('newPassword', setNewPassword)} error={fieldErrors.newPassword} />
              <Input icon="lock-closed-outline" label="Confirm new password" value={confirmPassword} placeholder="Type it again" secureTextEntry textContentType="newPassword" autoComplete="new-password" onChangeText={edit('confirmPassword', setConfirmPassword)} error={fieldErrors.confirmPassword} />
            </>
          )}

          <FormNotice message={error} />

          <FormErrorSummary message={describeFieldErrors(fieldErrors)} />

          {step === 'email' ? (
            <PrimaryButton icon="send-outline" title={isBusy ? 'Sending...' : 'Send code'} accessibilityLabel="Send code" onPress={sendCode} busy={isBusy} />
          ) : (
            <>
              <PrimaryButton icon="checkmark-done-outline" title={isBusy ? 'Saving...' : 'Reset password'} accessibilityLabel="Reset password" onPress={submitReset} busy={isBusy} />
              <View style={styles.linkRow}>
                <Pressable
                  accessibilityRole="button"
                  accessibilityLabel={resendIn > 0 ? `Resend code in ${resendIn} seconds` : 'Resend code'}
                  aria-disabled={isBusy || resendIn > 0}
                  onPress={sendCode}
                  disabled={isBusy || resendIn > 0}
                  style={styles.textLink}
                >
                  <Text style={[styles.link, { color: resendIn > 0 ? colors.textSecondary : colors.brandAlt }]}>
                    {resendIn > 0 ? `Resend code in ${resendIn}s` : 'Resend code'}
                  </Text>
                </Pressable>
                <Pressable
                  accessibilityRole="button"
                  accessibilityLabel="Use another email"
                  onPress={() => { setStep('email'); setCode(''); setError(null); setFieldErrors({}); setInfo(null); }}
                  style={styles.textLink}
                >
                  <Text style={[styles.link, { color: colors.brandAlt }]}>Use another email</Text>
                </Pressable>
              </View>
            </>
          )}
        </Card>

        <Pressable
          accessibilityRole="link"
          accessibilityLabel="Back to sign in"
          onPress={() => router.replace('/(auth)/login')}
          style={[styles.textLink, styles.backLink]}
        >
          <Text style={[styles.caption, { color: colors.brandAlt }]}>Back to sign in</Text>
        </Pressable>
      </ScrollView>
    </SafeAreaView>);
}

const styles = StyleSheet.create({
    safe: { flex: 1 },
    container: { flexGrow: 1, padding: 20, gap: 18, justifyContent: 'center' },
    header: { gap: 8 },
    iconMark: {
        width: 62,
        height: 62,
        borderRadius: 16,
        borderWidth: 1,
        alignItems: 'center',
        justifyContent: 'center',
    },
    title: { fontSize: 33, lineHeight: 38, fontWeight: '900' },
    subtitle: { fontSize: 16 },
    formCard: { gap: 14 },
    linkRow: { flexDirection: 'row', justifyContent: 'space-between', marginVertical: -6 },
    // 44 px tall so these text buttons are easy to tap (WCAG 2.5.8).
    textLink: { minHeight: 44, minWidth: 44, justifyContent: 'center', paddingHorizontal: 4 },
    backLink: { alignSelf: 'center' },
    link: { fontSize: 13, fontWeight: '800' },
    caption: { textAlign: 'center', fontWeight: '900' },
});
