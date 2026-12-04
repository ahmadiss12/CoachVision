import React from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { useRouter } from 'expo-router';
import { IconBadge } from '@/src/components/IconBadge';
import { useAppState } from '@/src/state/app-state';
import { getThemeColors } from '@/src/theme/colors';

export function ScreenHeader({ title, subtitle, icon, eyebrow, right, showBack = false, backHref = '/(app)/(tabs)', onBackPress }) {
    const router = useRouter();
    const { themeMode } = useAppState();
    const palette = getThemeColors(themeMode);
    const handleBack = () => {
        if (onBackPress) {
            onBackPress();
            return;
        }
        if (typeof router.canGoBack === 'function' && router.canGoBack()) {
            router.back();
            return;
        }
        router.replace(backHref);
    };
    return (
      <View style={styles.header}>
        <View style={styles.titleRow}>
          {showBack ? (
            <Pressable
              accessibilityLabel="Go back"
              accessibilityRole="button"
              onPress={handleBack}
              style={({ pressed }) => [
                styles.backButton,
                {
                  backgroundColor: palette.surfaceAlt,
                  borderColor: palette.border,
                  opacity: pressed ? 0.78 : 1,
                },
              ]}
            >
              <Ionicons name="chevron-back" size={22} color={palette.brandAlt} aria-hidden />
            </Pressable>
          ) : null}
          {/* The back button already leads the row; a second, decorative tile would crowd the title. */}
          {icon && !showBack ? <View aria-hidden accessibilityElementsHidden importantForAccessibility="no-hide-descendants"><IconBadge name={icon} /></View> : null}
          <View style={styles.copy}>
            {eyebrow ? <Text style={[styles.eyebrow, { color: palette.brandAlt }]}>{eyebrow}</Text> : null}
            <Text
              accessibilityRole="header"
              aria-level={1}
              style={[styles.title, showBack && styles.titleCompact, { color: palette.textPrimary }]}
            >
              {title}
            </Text>
          </View>
          {right}
        </View>
        {subtitle ? <Text style={[styles.subtitle, { color: palette.textSecondary }]}>{subtitle}</Text> : null}
      </View>
    );
}

const styles = StyleSheet.create({
    header: {
        gap: 8,
        marginTop: 8,
    },
    titleRow: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 12,
    },
    copy: {
        flex: 1,
        minWidth: 0,
    },
    // A real 44x44 target (WCAG 2.5.8), not a smaller box stretched with hitSlop.
    backButton: {
        width: 44,
        height: 44,
        borderRadius: 8,
        borderWidth: 1,
        alignItems: 'center',
        justifyContent: 'center',
    },
    eyebrow: {
        fontSize: 12,
        fontWeight: '900',
        textTransform: 'uppercase',
        marginBottom: 2,
    },
    title: {
        fontSize: 29,
        lineHeight: 34,
        fontWeight: '900',
    },
    // Sub-pages: one line for most titles at 390 px; longer ones wrap, never truncate.
    titleCompact: {
        fontSize: 24,
        lineHeight: 30,
    },
    subtitle: {
        fontSize: 15,
        lineHeight: 21,
    },
});
