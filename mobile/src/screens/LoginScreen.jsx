import { Ionicons } from '@expo/vector-icons';
import { useLocalSearchParams, useRouter } from 'expo-router';
import React, { useState } from 'react';
import { Platform, Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Card } from '../components/Card';
import { FormErrorSummary, FormNotice } from '../components/FormNotice';
import { Input } from '../components/Input';
import { PrimaryButton } from '../components/PrimaryButton';
import { describeFieldErrors, getLoginErrors, withoutFieldError } from '../services/validation/auth-form';
import { useAppState } from '../state/app-state';
import { getThemeColors } from '../theme/colors';

function hasSavedBodyProfile(user) {
    return Boolean(user?.date_of_birth && user?.height_cm && user?.weight_kg);
}

export function LoginScreen() {
    const router = useRouter();
    const params = useLocalSearchParams();
    const { login, loadCurrentUser, saveGoals, isBusy, latestError, clearError, themeMode } = useAppState();
    const colors = getThemeColors(themeMode);
    // Arriving from a password reset: the email is filled in and a note confirms it worked.
    const justReset = params?.reset === '1';
    const [email, setEmail] = useState(params?.email ? String(params.email) : '');
    const [password, setPassword] = useState('');
    const [fieldErrors, setFieldErrors] = useState({});
    const editField = (field, setter) => (value) => {
        setter(value);
        setFieldErrors((current) => withoutFieldError(current, field));
        if (latestError) {
            clearError();
        }
    };
    const handleLogin = async () => {
        clearError();
        const errors = getLoginErrors({ email, password });
        setFieldErrors(errors);
        if (Object.keys(errors).length > 0) {
            return;
        }
        const user = await login({ email: email.trim(), password });
        if (user) {
            // Only clients have a body profile to fill in; trainers and admins
            // go straight to their tabs, as they do after registering.
            const needsBodyProfile = user.role === 'client' && !hasSavedBodyProfile(user);
            router.replace(needsBodyProfile ? '/(app)/onboarding-profile' : '/');
        }
    };
    return (<SafeAreaView style={[styles.safe, { backgroundColor: colors.background }]}>
      <ScrollView contentContainerStyle={styles.container} keyboardShouldPersistTaps="handled">
        <View style={styles.header}>
          <View style={[styles.iconMark, { backgroundColor: colors.surface, borderColor: colors.border }]}>
            <Ionicons name="lock-closed-outline" size={30} color={colors.brandAlt} />
          </View>
          <Text accessibilityRole="header" style={[styles.title, { color: colors.textPrimary }]}>Welcome back</Text>
          <Text style={[styles.subtitle, { color: colors.textSecondary }]}>Sign in to continue training.</Text>
        </View>

        <Card style={styles.formCard}>
          <Input
            icon="mail-outline"
            label="Email"
            value={email}
            placeholder="you@example.com"
            keyboardType="email-address"
            textContentType="emailAddress"
            onChangeText={editField('email', setEmail)}
            error={fieldErrors.email}
          />
          <Input
            icon="key-outline"
            label="Password"
            value={password}
            placeholder="Password"
            secureTextEntry
            textContentType="password"
            onChangeText={editField('password', setPassword)}
            error={fieldErrors.password}
          />

          <Pressable
            accessibilityRole="link"
            onPress={() => router.push({ pathname: '/(auth)/forgot-password', params: { email: email.trim() } })}
            accessibilityLabel="Forgot password?"
            style={styles.forgotLink}
          >
            <Text style={[styles.link, { color: colors.brandAlt }]}>Forgot password?</Text>
          </Pressable>

          {justReset && !latestError ? (
            <FormNotice tone="success" message="Password changed. Sign in with your new password." />
          ) : null}

          <FormNotice message={latestError} />

          <FormErrorSummary message={describeFieldErrors(fieldErrors)} />

          <PrimaryButton
            icon="log-in-outline"
            title={isBusy ? 'Signing in...' : 'Sign in'}
            onPress={handleLogin}
            busy={isBusy}
            accessibilityLabel="Sign in"
          />

          {__DEV__ && Platform.OS === 'web' ? (
            <Pressable
              accessibilityRole="button"
              accessibilityLabel="Dev sign in"
              aria-disabled={isBusy}
              style={({ pressed }) => [
                styles.devButton,
                { borderColor: colors.border, backgroundColor: colors.surfaceAlt, opacity: pressed ? 0.82 : 1 },
              ]}
              disabled={isBusy}
              onPress={async () => {
                clearError();
                const user = await login({ email: 'admin@coachvision.test', password: 'Admin1234' });
                if (!user) {
                  return;
                }
                await loadCurrentUser();
                saveGoals({ targetWeightKg: 75, targetBodyFatPercent: 15, weeklyWorkoutTarget: 4 });
                router.replace('/(app)/(tabs)');
              }}
            >
              <Ionicons name="construct-outline" size={16} color={colors.textSecondary} aria-hidden />
              <Text style={[styles.devButtonText, { color: colors.textSecondary }]}>Dev sign in</Text>
            </Pressable>
          ) : null}
        </Card>

        <View style={styles.captionRow}>
          <Text style={[styles.caption, { color: colors.textSecondary }]}>New here?</Text>
          <Pressable
            accessibilityRole="link"
            accessibilityLabel="Create account"
            onPress={() => router.push('/(auth)/register')}
            style={styles.textLink}
          >
            <Text style={[styles.link, { color: colors.brandAlt }]}>Create account</Text>
          </Pressable>
        </View>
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
    captionRow: { flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 4 },
    caption: { textAlign: 'center', fontWeight: '700' },
    link: { fontWeight: '900' },
    // 44 px tall so the link is easy to tap (WCAG 2.5.8).
    textLink: { minHeight: 44, minWidth: 44, justifyContent: 'center', paddingHorizontal: 4 },
    forgotLink: { alignSelf: 'flex-end', minHeight: 44, minWidth: 44, justifyContent: 'center', paddingHorizontal: 4, marginVertical: -6 },
    devButton: {
        minHeight: 44,
        paddingVertical: 10,
        borderRadius: 8,
        borderWidth: 1,
        alignItems: 'center',
        justifyContent: 'center',
        flexDirection: 'row',
        gap: 8,
    },
    devButtonText: { fontSize: 13, fontWeight: '800' },
});
