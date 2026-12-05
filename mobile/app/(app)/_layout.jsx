import { Redirect, Stack, useSegments } from 'expo-router';
import { oneCopy } from '@/src/navigation/one-copy';
import { useAppState } from '@/src/state/app-state';
export default function AppLayout() {
    const segments = useSegments();
    const { isHydrating, isAuthenticated, needsOnboarding, needsGoalsOnboarding } = useAppState();
    if (isHydrating) {
        return null;
    }
    if (!isAuthenticated) {
        return <Redirect href="/(auth)/login"/>;
    }
    const currentLeaf = segments[segments.length - 1];
    if (needsOnboarding && currentLeaf !== 'onboarding-profile') {
        return <Redirect href="/(app)/onboarding-profile"/>;
    }
    if (!needsOnboarding && needsGoalsOnboarding && currentLeaf !== 'onboarding-goals') {
        return <Redirect href="/(app)/onboarding-goals"/>;
    }
    return (<Stack screenOptions={{ headerShown: false }}>
      <Stack.Screen name="(tabs)"/>
      <Stack.Screen name="onboarding-profile" dangerouslySingular={oneCopy}/>
      <Stack.Screen name="onboarding-goals" dangerouslySingular={oneCopy}/>
      <Stack.Screen name="profile-edit" dangerouslySingular={oneCopy}/>
      <Stack.Screen name="change-password" dangerouslySingular={oneCopy}/>
      <Stack.Screen name="goals" dangerouslySingular={oneCopy}/>
      <Stack.Screen name="body-progress" dangerouslySingular={oneCopy}/>
      <Stack.Screen name="workout-setup" dangerouslySingular={oneCopy}/>
      {/* No swipe-back mid-workout: the screen asks before leaving. */}
      <Stack.Screen name="workout-live" dangerouslySingular={oneCopy} options={{ gestureEnabled: false }}/>
      <Stack.Screen name="session-summary" dangerouslySingular={oneCopy}/>
      <Stack.Screen name="history" dangerouslySingular={oneCopy}/>
      <Stack.Screen name="client-sessions" dangerouslySingular={oneCopy}/>
      <Stack.Screen name="client-session-detail" dangerouslySingular={oneCopy}/>
      <Stack.Screen name="my-coach" dangerouslySingular={oneCopy}/>
      <Stack.Screen name="program-builder" dangerouslySingular={oneCopy}/>
      <Stack.Screen name="assign-program" dangerouslySingular={oneCopy}/>
      <Stack.Screen name="chat" dangerouslySingular={oneCopy}/>
      <Stack.Screen name="plans" dangerouslySingular={oneCopy}/>
    </Stack>);
}
