import { Redirect } from 'expo-router';
import { Ionicons } from '@expo/vector-icons';
import { StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { PrimaryButton } from '@/src/components/PrimaryButton';
import { NETWORK_ERROR_MESSAGE } from '@/src/services/api/client';
import { useAppState } from '@/src/state/app-state';
import { getThemeColors } from '@/src/theme/colors';

/** Start-up couldn't reach the server: say so and offer Try again. */
function StartupError({ message, onRetry, themeMode }) {
    const colors = getThemeColors(themeMode);
    return (<SafeAreaView role="main" style={[styles.safe, { backgroundColor: colors.background }]}>
      <View style={styles.body}>
        <Ionicons name="cloud-offline-outline" size={44} color={colors.textSecondary} aria-hidden />
        <Text accessibilityRole="header" style={[styles.title, { color: colors.textPrimary }]}>
          Can&apos;t reach CoachVision
        </Text>
        <Text style={[styles.message, { color: colors.textSecondary }]}>
          {message === NETWORK_ERROR_MESSAGE
            ? "Check your internet connection, then try again. You're still signed in."
            : message}
        </Text>
        <PrimaryButton title="Try again" icon="refresh" onPress={onRetry} style={styles.button} />
      </View>
    </SafeAreaView>);
}

export default function IndexRoute() {
    const { isHydrating, isAuthenticated, needsOnboarding, needsGoalsOnboarding, startupError, retryStartup, themeMode } = useAppState();
    if (isHydrating)
        return null;
    if (startupError)
        return <StartupError message={startupError} onRetry={retryStartup} themeMode={themeMode} />;
    if (!isAuthenticated)
        return <Redirect href="/(auth)/welcome"/>;
    if (needsOnboarding)
        return <Redirect href="/(app)/onboarding-profile"/>;
    if (needsGoalsOnboarding)
        return <Redirect href="/(app)/onboarding-goals"/>;
    return <Redirect href="/(app)/(tabs)"/>;
}

const styles = StyleSheet.create({
    safe: { flex: 1 },
    body: { flex: 1, alignItems: 'center', justifyContent: 'center', padding: 24, gap: 12 },
    title: { fontSize: 22, fontWeight: '900', textAlign: 'center' },
    message: { fontSize: 15, lineHeight: 22, fontWeight: '600', textAlign: 'center', maxWidth: 360 },
    button: { alignSelf: 'stretch', maxWidth: 360, width: '100%', marginTop: 8 },
});
