import { Ionicons } from '@expo/vector-icons';
import { Tabs } from 'expo-router';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { useAppState } from '@/src/state/app-state';
import { getThemeColors } from '@/src/theme/colors';
export default function TabsLayout() {
    const { themeMode, userRole } = useAppState();
    const colors = getThemeColors(themeMode);
    // Android draws the app behind its back/home buttons (edge-to-edge), so the
    // tab bar must add their height itself; a fixed height put the tabs under them.
    // The tab screens leave out the bottom edge for the same reason.
    const insets = useSafeAreaInsets();
    const isClient = userRole === 'client';
    const isTrainer = userRole === 'trainer';
    const isAdmin = userRole === 'admin';
    return (<Tabs screenOptions={{
            headerShown: false,
            tabBarStyle: {
                backgroundColor: colors.surface,
                borderTopColor: colors.border,
                height: 68 + insets.bottom,
                paddingBottom: 8 + insets.bottom,
                paddingTop: 8,
            },
            tabBarActiveTintColor: colors.brandAlt,
            tabBarInactiveTintColor: colors.textSecondary,
            tabBarLabelStyle: {
                fontWeight: '800',
                fontSize: 11,
            },
        }}>
      <Tabs.Screen name="index" options={{
            title: 'Home',
            href: isClient ? undefined : null,
            tabBarIcon: ({ color, focused }) => <Ionicons name={focused ? 'home' : 'home-outline'} color={color} size={22}/>,
        }}/>
      <Tabs.Screen name="workout" options={{
            title: 'Workout',
            href: isClient ? undefined : null,
            tabBarIcon: ({ color, focused }) => <Ionicons name={focused ? 'barbell' : 'barbell-outline'} color={color} size={22}/>,
        }}/>
      <Tabs.Screen name="clients" options={{
            title: 'Clients',
            href: isTrainer ? undefined : null,
            tabBarIcon: ({ color, focused }) => <Ionicons name={focused ? 'people' : 'people-outline'} color={color} size={22}/>,
        }}/>
      <Tabs.Screen name="programs" options={{
            title: 'Programs',
            href: isTrainer ? undefined : null,
            tabBarIcon: ({ color, focused }) => <Ionicons name={focused ? 'reader' : 'reader-outline'} color={color} size={22}/>,
        }}/>
      <Tabs.Screen name="invites" options={{
            title: 'Invites',
            href: isTrainer ? undefined : null,
            tabBarIcon: ({ color, focused }) => <Ionicons name={focused ? 'mail-open' : 'mail-open-outline'} color={color} size={22}/>,
        }}/>
      <Tabs.Screen name="users" options={{
            title: 'Users',
            href: isAdmin ? undefined : null,
            tabBarIcon: ({ color, focused }) => <Ionicons name={focused ? 'shield-checkmark' : 'shield-checkmark-outline'} color={color} size={22}/>,
        }}/>
      <Tabs.Screen name="settings" options={{
            title: 'Settings',
            tabBarIcon: ({ color, focused }) => <Ionicons name={focused ? 'options' : 'options-outline'} color={color} size={22}/>,
        }}/>
      <Tabs.Screen name="profile" options={{
            title: 'Profile',
            tabBarIcon: ({ color, focused }) => <Ionicons name={focused ? 'person-circle' : 'person-circle-outline'} color={color} size={23}/>,
        }}/>
    </Tabs>);
}
