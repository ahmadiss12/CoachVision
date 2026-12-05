import { useFocusEffect } from 'expo-router';
import React, { useCallback, useState } from 'react';
import { Platform, StyleSheet, View } from 'react-native';
import { WebView } from 'react-native-webview';
import { POSE_AI_BASE_URL, POSE_AI_PREFETCH_HTML } from '../services/pose-ai-loader';

/**
 * Downloads and saves the pose AI in the background while the person picks
 * an exercise, so the live workout can start straight away. Once the files
 * are saved this does nothing.
 *
 * It only runs while Workout setup is on screen: Android pauses hidden pages,
 * and a paused download would hold up the live workout. Leaving the screen
 * stops it; files that finished are kept and the live page fetches the rest.
 */
export function AiPrefetch() {
    const [isFocused, setIsFocused] = useState(false);
    useFocusEffect(useCallback(() => {
        setIsFocused(true);
        return () => setIsFocused(false);
    }, []));
    if (Platform.OS === 'web' || !isFocused) {
        return null;
    }
    return (
      <View
        pointerEvents="none"
        style={styles.hidden}
        accessibilityElementsHidden
        importantForAccessibility="no-hide-descendants"
      >
        <WebView
          source={{ html: POSE_AI_PREFETCH_HTML, baseUrl: POSE_AI_BASE_URL }}
          originWhitelist={['*']}
          javaScriptEnabled
          domStorageEnabled
          style={styles.webView}
        />
      </View>
    );
}

const styles = StyleSheet.create({
    hidden: {
        position: 'absolute',
        left: 0,
        top: 0,
        width: 1,
        height: 1,
        opacity: 0,
    },
    webView: { width: 1, height: 1 },
});
