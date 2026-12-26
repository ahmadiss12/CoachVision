import React, { useId, useState } from 'react';
import { Pressable, StyleSheet, Text, TextInput, View } from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { toPlainDigits } from '@/src/services/number-input';
import { useAppState } from '@/src/state/app-state';
import { getThemeColors } from '@/src/theme/colors';

const NUMBER_KEYBOARDS = ['numeric', 'number-pad', 'decimal-pad'];

/**
 * A labelled text field. `error` outlines it in red, marks it invalid for
 * screen readers and shows the message under it. Password fields
 * (secureTextEntry) get a 44x44 eye button to show or hide what was typed.
 */
export function Input({
    label,
    value,
    placeholder,
    secureTextEntry,
    keyboardType,
    autoCapitalize = 'none',
    editable = true,
    onChangeText,
    icon,
    error,
    hint,
    ...props
}) {
    const { themeMode } = useAppState();
    const palette = getThemeColors(themeMode);
    const [isFocused, setIsFocused] = useState(false);
    const [isRevealed, setIsRevealed] = useState(false);
    const messageId = `field-msg-${useId().replace(/[^A-Za-z0-9_-]/g, '')}`;
    const message = error || hint;
    const isPassword = Boolean(secureTextEntry);
    return (<View style={styles.container}>
      <Text style={[styles.label, { color: palette.textSecondary }]}>{label}</Text>
      <View style={[
            styles.inputShell,
            {
                borderColor: error ? palette.danger : isFocused ? palette.brandAlt : palette.fieldBorder,
                borderWidth: error || isFocused ? 2 : 1,
                paddingHorizontal: error || isFocused ? 13 : 14,
                paddingRight: isPassword ? 0 : undefined,
                backgroundColor: palette.surface,
            },
        ]}>
        {icon ? <Ionicons name={icon} size={18} color={isFocused ? palette.brandAlt : palette.textSecondary} aria-hidden /> : null}
        <TextInput
          value={value}
          placeholder={placeholder}
          placeholderTextColor={palette.textSecondary}
          secureTextEntry={isPassword && !isRevealed}
          keyboardType={keyboardType}
          autoCapitalize={autoCapitalize}
          editable={editable}
          style={[styles.input, { color: palette.textPrimary }]}
          onChangeText={NUMBER_KEYBOARDS.includes(keyboardType) ? (text) => onChangeText?.(toPlainDigits(text)) : onChangeText}
          onFocus={() => setIsFocused(true)}
          onBlur={() => setIsFocused(false)}
          accessibilityLabel={label}
          accessibilityHint={message}
          aria-invalid={error ? true : undefined}
          aria-describedby={message ? messageId : undefined}
          {...props}
        />
        {isPassword ? (
          <Pressable
            accessibilityRole="button"
            accessibilityLabel={isRevealed ? 'Hide password' : 'Show password'}
            onPress={() => setIsRevealed((current) => !current)}
            style={({ pressed }) => [styles.eyeButton, { opacity: pressed ? 0.7 : 1 }]}
          >
            <Ionicons name={isRevealed ? 'eye-off-outline' : 'eye-outline'} size={20} color={palette.textSecondary} aria-hidden />
          </Pressable>
        ) : null}
      </View>
      {error ? (
        <View style={styles.messageRow}>
          <Ionicons name="alert-circle" size={15} color={palette.danger} aria-hidden />
          <Text nativeID={messageId} id={messageId} style={[styles.message, styles.messageText, { color: palette.danger }]}>{error}</Text>
        </View>
      ) : hint ? (<Text nativeID={messageId} id={messageId} style={[styles.message, { color: palette.textSecondary }]}>{hint}</Text>) : null}
    </View>);
}
const styles = StyleSheet.create({
    container: { gap: 8 },
    label: { fontSize: 13, fontWeight: '700' },
    inputShell: {
        minHeight: 48,
        borderWidth: 1,
        borderRadius: 8,
        paddingHorizontal: 14,
        flexDirection: 'row',
        alignItems: 'center',
        gap: 10,
    },
    messageRow: { flexDirection: 'row', alignItems: 'flex-start', gap: 6 },
    messageText: { flex: 1 },
    message: { fontSize: 13, fontWeight: '600', lineHeight: 18 },
    input: {
        flex: 1,
        paddingVertical: 12,
        fontSize: 16,
        minWidth: 0,
    },
    eyeButton: {
        width: 44,
        height: 44,
        alignItems: 'center',
        justifyContent: 'center',
    },
});
