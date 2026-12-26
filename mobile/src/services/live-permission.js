import * as SecureStore from 'expo-secure-store';

// Bump this version before materially changing what we collect or share.
const key = id => 'coachvision.live-analysis.v1.' + id;
const withdrawn = new Set();

export async function canUseLiveAnalysis(id) {
    if (!id || withdrawn.has(id)) return false;
    try {
        const value = await SecureStore.getItemAsync(key(id));
        return value === 'allowed' && !withdrawn.has(id);
    } catch {
        return false;
    }
}

export async function rememberLiveAnalysis(id) {
    if (!id) return;
    try {
        await SecureStore.setItemAsync(key(id), 'allowed');
        withdrawn.delete(id);
    } catch {
        // Consent remains valid for this workout only.
    }
}

export async function withdrawLiveAnalysis(id) {
    if (!id) return false;
    withdrawn.add(id);
    try {
        await SecureStore.deleteItemAsync(key(id));
        return true;
    } catch {
        return false;
    }
}
