import React from 'react';
import { ActivityIndicator, Pressable, StyleSheet, Text, View } from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { useAppState } from '@/src/state/app-state';
import { getThemeColors } from '@/src/theme/colors';

/**
 * The app's main button. Screen readers hear it as a button named after its
 * title, and hear when it is disabled or busy. `busy` shows a spinner in place
 * of the icon and blocks presses.
 *
 * accessibilityState is sent for iOS/Android; aria-disabled / aria-busy are
 * sent as well because react-native-web 0.21 ignores accessibilityState.
 */
export function PrimaryButton({
    title,
    onPress,
    variant = 'primary',
    disabled,
    busy = false,
    icon,
    iconPosition = 'left',
    style,
    textStyle,
    accessibilityLabel,
    ...props
}) {
    const { themeMode } = useAppState();
    const palette = getThemeColors(themeMode);
    const isBusy = busy === true;
    const isDisabled = disabled === true || disabled === 'true' || isBusy;
    const isSecondary = variant === 'secondary';
    const isDanger = variant === 'danger';
    const isGhost = variant === 'ghost';
    const backgroundColor = isDanger
        ? palette.dangerStrong
        : isSecondary
            ? palette.surfaceAlt
            : isGhost
                ? 'transparent'
                : palette.brand;
    const foregroundColor = isSecondary || isGhost
        ? palette.textPrimary
        : '#FFFFFF';
    const iconNode = isBusy ? (
      <ActivityIndicator size="small" color={foregroundColor} accessibilityElementsHidden importantForAccessibility="no-hide-descendants" aria-hidden />
    ) : icon ? (
      <View accessibilityElementsHidden importantForAccessibility="no-hide-descendants" aria-hidden>
        <Ionicons name={icon} size={18} color={foregroundColor} />
      </View>
    ) : null;
    return (<Pressable
      accessibilityRole="button"
      accessibilityLabel={accessibilityLabel ?? title}
      accessibilityState={{ disabled: isDisabled, busy: isBusy }}
      aria-disabled={isDisabled}
      aria-busy={isBusy}
      disabled={isDisabled}
      style={({ pressed }) => [
            styles.button,
            {
                backgroundColor,
                borderColor: isGhost ? 'transparent' : isSecondary ? palette.border : backgroundColor,
                opacity: isDisabled && !isBusy ? 0.5 : pressed ? 0.82 : 1,
            },
            style,
        ]}
      onPress={onPress}
      {...props}
    >
      {iconPosition === 'left' ? iconNode : null}
      <Text style={[styles.text, { color: foregroundColor }, textStyle]} numberOfLines={1}>
        {title}
      </Text>
      {iconPosition === 'right' ? iconNode : null}
    </Pressable>);
}
const styles = StyleSheet.create({
    button: {
        minHeight: 48,
        borderRadius: 8,
        borderWidth: 1,
        paddingVertical: 12,
        paddingHorizontal: 16,
        alignItems: 'center',
        justifyContent: 'center',
        flexDirection: 'row',
        gap: 8,
    },
    text: {
        fontSize: 16,
        fontWeight: '800',
    },
});
