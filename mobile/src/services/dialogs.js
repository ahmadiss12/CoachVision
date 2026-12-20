import { Alert, Platform } from 'react-native';

// Alert.alert does nothing on web, so confirm there with the browser dialog.
export function confirmAction(title, message, actionText, onConfirm) {
    if (Platform.OS === 'web') {
        if (typeof window !== 'undefined' && window.confirm(`${title}\n\n${message}`)) {
            onConfirm();
        }
        return;
    }
    Alert.alert(title, message, [
        { text: 'Cancel', style: 'cancel' },
        { text: actionText, style: 'destructive', onPress: onConfirm },
    ]);
}

export function showMessage(title, message) {
    if (Platform.OS === 'web') {
        if (typeof window !== 'undefined') window.alert(`${title}\n\n${message}`);
        return;
    }
    Alert.alert(title, message);
}
