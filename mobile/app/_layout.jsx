import { useEffect } from 'react';
import { Platform } from 'react-native';
import { Stack, usePathname } from 'expo-router';
import { StatusBar } from 'expo-status-bar';
import 'react-native-reanimated';
import { AppStateProvider, useAppState } from '@/src/state/app-state';
import { getThemeColors } from '@/src/theme/colors';
function RootNavigator() {
    const pathname = usePathname();
    useEffect(() => {
        if (Platform.OS === 'web') {
            const page = pathname.split('/').pop().replace(/-/g, ' ') || 'Home';
            document.title = page.charAt(0).toUpperCase() + page.slice(1) + ' · CoachVision';
        }
    }, [pathname]);

    const { themeMode } = useAppState();
    const palette = getThemeColors(themeMode);
    return (<>
      <Stack screenOptions={{
            headerShown: false,
            // Small global offset so content doesn't touch status/notification area.
            contentStyle: { backgroundColor: palette.background, paddingTop: 4 },
        }}>
        <Stack.Screen name="index"/>
        <Stack.Screen name="(auth)"/>
        <Stack.Screen name="(app)"/>
      </Stack>
      <StatusBar style={themeMode === 'dark' ? 'light' : 'dark'}/>
    </>);
}
export default function RootLayout() {
    return (<AppStateProvider>
      <RootNavigator />
    </AppStateProvider>);
}
