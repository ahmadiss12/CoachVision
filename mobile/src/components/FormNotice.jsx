import React from 'react';
import { StyleSheet, Text, View } from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { useAppState } from '@/src/state/app-state';
import { getThemeColors } from '@/src/theme/colors';

const TONE_ICONS = {
    danger: 'alert-circle-outline',
    success: 'checkmark-circle-outline',
    info: 'information-circle-outline',
};

/**
 * A boxed message for a whole form: a server reply such as "Email already
 * registered", or a success note. Errors are announced as alerts; other tones
 * are polite status messages. Field problems go under their own field instead.
 */
export function FormNotice({ message, tone = 'danger', icon, style }) {
    const { themeMode } = useAppState();
    const colors = getThemeColors(themeMode);
    if (!message) {
        return null;
    }
    const color = tone === 'success' ? colors.success : tone === 'info' ? colors.brandAlt : colors.danger;
    const isError = tone === 'danger';
    return (
      <View
        accessibilityLiveRegion={isError ? 'assertive' : 'polite'}
        role={isError ? 'alert' : 'status'}
        style={[styles.box, { backgroundColor: `${color}18`, borderColor: `${color}55` }, style]}
      >
        <Ionicons name={icon ?? TONE_ICONS[tone] ?? TONE_ICONS.danger} size={18} color={color} aria-hidden />
        <Text style={[styles.text, { color: tone === 'info' ? colors.textPrimary : color }]}>{message}</Text>
      </View>
    );
}

/** The one line by the submit button: "Fix the 2 highlighted fields to continue." */
export function FormErrorSummary({ message, style }) {
    const { themeMode } = useAppState();
    const colors = getThemeColors(themeMode);
    if (!message) {
        return null;
    }
    return (
      <Text
        accessibilityLiveRegion="polite"
        role="status"
        style={[styles.summary, { color: colors.danger }, style]}
      >
        {message}
      </Text>
    );
}

const styles = StyleSheet.create({
    box: {
        borderWidth: 1,
        borderRadius: 8,
        padding: 10,
        flexDirection: 'row',
        gap: 8,
        alignItems: 'center',
    },
    text: { flex: 1, fontSize: 13, fontWeight: '700', lineHeight: 18 },
    summary: { fontSize: 13, fontWeight: '700', lineHeight: 18, textAlign: 'center' },
});
