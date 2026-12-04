import { Ionicons } from '@expo/vector-icons';
import { useRouter } from 'expo-router';
import React, { useState } from 'react';
import { Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Card } from '../components/Card';
import { FormErrorSummary, FormNotice } from '../components/FormNotice';
import { Input } from '../components/Input';
import { PrimaryButton } from '../components/PrimaryButton';
import { LEGAL_PAGES, openLegalPage } from '../services/legal-pages';
import {
    DISPLAY_NAME_MAX,
    describeFieldErrors,
    getLiveConfirmError,
    getRegisterErrors,
    withoutFieldError,
} from '../services/validation/auth-form';
import { useAppState } from '../state/app-state';
import { getThemeColors } from '../theme/colors';

export function RegisterScreen() {
    const router = useRouter();
    const { register, isBusy, latestError, clearError, themeMode } = useAppState();
    const colors = getThemeColors(themeMode);
    const [name, setName] = useState('');
    const [email, setEmail] = useState('');
    const [password, setPassword] = useState('');
    const [confirmPassword, setConfirmPassword] = useState('');
    const [role, setRole] = useState('client');
    const [fieldErrors, setFieldErrors] = useState({});
    // A mismatch shows under Confirm while typing, once it is as long as the password.
    const confirmError = fieldErrors.confirmPassword || getLiveConfirmError(password, confirmPassword);
    const editField = (field, setter) => (value) => {
        setter(value);
        setFieldErrors((current) => withoutFieldError(current, field));
        if (latestError) {
            clearError();
        }
    };
    const handleRegister = async () => {
        clearError();
        const errors = getRegisterErrors({ name, email, password, confirmPassword });
        setFieldErrors(errors);
        if (Object.keys(errors).length > 0) {
            return;
        }
        const user = await register({ email: email.trim(), password, role, displayName: name.trim() });
        if (user) {
            if (user.role === 'client') {
                router.replace('/(app)/onboarding-profile');
            } else {
                router.replace('/(app)/(tabs)');
            }
        }
    };
    return (<SafeAreaView style={[styles.safe, { backgroundColor: colors.background }]}>
      <ScrollView contentContainerStyle={styles.container} keyboardShouldPersistTaps="handled">
        <View style={styles.header}>
          <View style={[styles.iconMark, { backgroundColor: colors.surface, borderColor: colors.border }]}>
            <Ionicons name="person-add-outline" size={30} color={colors.brandAlt} />
          </View>
          <Text accessibilityRole="header" style={[styles.title, { color: colors.textPrimary }]}>Create account</Text>
          <Text style={[styles.subtitle, { color: colors.textSecondary }]}>Build your personal training profile.</Text>
        </View>

        <Card style={styles.formCard}>
          <Input
            icon="person-outline"
            label="Your name"
            value={name}
            placeholder="e.g. Lina Haddad"
            autoCapitalize="words"
            textContentType="name"
            autoComplete="name"
            maxLength={DISPLAY_NAME_MAX}
            onChangeText={editField('name', setName)}
            error={fieldErrors.name}
          />
          <View
            accessibilityRole="radiogroup"
            accessibilityLabel="I am a"
            role="radiogroup"
            aria-label="I am a"
            style={styles.roleRow}
          >
            <RoleOption
              icon="fitness-outline"
              title="Client"
              subtitle="Train with AI feedback"
              selected={role === 'client'}
              colors={colors}
              onPress={() => setRole('client')}
            />
            <RoleOption
              icon="clipboard-outline"
              title="Trainer"
              subtitle="Coach your clients"
              selected={role === 'trainer'}
              colors={colors}
              onPress={() => setRole('trainer')}
            />
          </View>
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
            placeholder="At least 6 characters"
            secureTextEntry
            textContentType="newPassword"
            onChangeText={editField('password', setPassword)}
            error={fieldErrors.password}
          />
          <Input
            icon="shield-checkmark-outline"
            label="Confirm password"
            value={confirmPassword}
            placeholder="Repeat password"
            secureTextEntry
            textContentType="newPassword"
            onChangeText={editField('confirmPassword', setConfirmPassword)}
            error={confirmError}
          />

          <FormNotice message={latestError} />

          <FormErrorSummary message={describeFieldErrors(fieldErrors)} />

          <PrimaryButton
            icon="arrow-forward-circle-outline"
            iconPosition="right"
            title={isBusy ? 'Creating account...' : 'Create account'}
            accessibilityLabel="Create account"
            onPress={handleRegister}
            busy={isBusy}
          />
          <Text style={[styles.consent, { color: colors.textSecondary }]}>
            CoachVision is free to use. By creating an account you agree to our{' '}
            <Text
              accessibilityRole="link"
              onPress={() => openLegalPage(LEGAL_PAGES.privacy)}
              style={[styles.link, { color: colors.brandAlt }]}
            >
              Privacy Policy
            </Text>
            .
          </Text>
        </Card>

        <View style={styles.captionRow}>
          <Text style={[styles.caption, { color: colors.textSecondary }]}>Already have an account?</Text>
          <Pressable
            accessibilityRole="link"
            accessibilityLabel="Sign in"
            onPress={() => router.replace('/(auth)/login')}
            style={styles.textLink}
          >
            <Text style={[styles.link, { color: colors.brandAlt }]}>Sign in</Text>
          </Pressable>
        </View>
      </ScrollView>
    </SafeAreaView>);
}

function RoleOption({ icon, title, subtitle, selected, colors, onPress }) {
    return (
      <Pressable
        onPress={onPress}
        accessibilityRole="radio"
        accessibilityLabel={`${title}: ${subtitle}`}
        accessibilityState={{ checked: selected }}
        role="radio"
        aria-checked={selected}
        aria-label={`${title}: ${subtitle}`}
        style={[
            styles.roleOption,
            {
                backgroundColor: selected ? `${colors.brandAlt}1A` : colors.background,
                borderColor: selected ? colors.brandAlt : colors.border,
            },
        ]}
      >
        <Ionicons name={icon} size={22} color={selected ? colors.brandAlt : colors.textSecondary} aria-hidden />
        <Text style={[styles.roleTitle, { color: selected ? colors.brandAlt : colors.textPrimary }]}>{title}</Text>
        <Text style={[styles.roleSubtitle, { color: colors.textSecondary }]}>{subtitle}</Text>
      </Pressable>
    );
}

const styles = StyleSheet.create({
    consent: { fontSize: 13, lineHeight: 19, textAlign: 'center' },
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
    roleRow: { flexDirection: 'row', gap: 10 },
    roleOption: {
        flex: 1,
        borderWidth: 1.5,
        borderRadius: 12,
        padding: 12,
        alignItems: 'center',
        gap: 4,
    },
    roleTitle: { fontSize: 15, fontWeight: '900' },
    roleSubtitle: { fontSize: 11, fontWeight: '600', textAlign: 'center' },
    captionRow: { flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 4 },
    caption: { textAlign: 'center', fontWeight: '700' },
    link: { fontWeight: '900' },
    // 44 px tall so the link is easy to tap (WCAG 2.5.8).
    textLink: { minHeight: 44, minWidth: 44, justifyContent: 'center', paddingHorizontal: 4 },
});
