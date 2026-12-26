import { Redirect, Stack } from 'expo-router';
import { oneCopy } from '@/src/navigation/one-copy';
import { useAppState } from '@/src/state/app-state';
export default function AuthLayout() {
    const { isHydrating, isAuthenticated } = useAppState();
    if (isHydrating) {
        return null;
    }
    if (isAuthenticated) {
        return <Redirect href="/(app)/(tabs)"/>;
    }
    return (<Stack screenOptions={{ headerShown: false }}>
      <Stack.Screen name="welcome" dangerouslySingular={oneCopy}/>
      <Stack.Screen name="login" dangerouslySingular={oneCopy}/>
      <Stack.Screen name="register" dangerouslySingular={oneCopy}/>
      <Stack.Screen name="forgot-password" dangerouslySingular={oneCopy}/>
    </Stack>);
}
