import React from 'react';
import { StyleSheet, View } from 'react-native';
import Svg, { Circle } from 'react-native-svg';

/**
 * A round progress meter with content in the middle.
 * `progress` is 0 to 1. The ring itself is hidden from screen readers;
 * give the wrapper an accessibilityLabel that says the value in words.
 */
export function ProgressRing({ size = 116, stroke = 11, progress = 0, color, trackColor, children, style, ...rest }) {
    const radius = (size - stroke) / 2;
    const circumference = 2 * Math.PI * radius;
    const clamped = Math.max(0, Math.min(1, Number(progress) || 0));
    // A tiny visible arc for "just started" reads better than an empty ring.
    const shown = clamped > 0 ? Math.max(clamped, 0.03) : 0;
    return (
      <View style={[{ width: size, height: size }, style]} {...rest}>
        <Svg width={size} height={size} aria-hidden importantForAccessibility="no-hide-descendants">
          <Circle cx={size / 2} cy={size / 2} r={radius} stroke={trackColor} strokeWidth={stroke} fill="none" />
          {shown > 0 ? (
            <Circle
              cx={size / 2}
              cy={size / 2}
              r={radius}
              stroke={color}
              strokeWidth={stroke}
              fill="none"
              strokeLinecap="round"
              strokeDasharray={`${circumference} ${circumference}`}
              strokeDashoffset={circumference * (1 - shown)}
              transform={`rotate(-90 ${size / 2} ${size / 2})`}
            />
          ) : null}
        </Svg>
        <View style={styles.center}>{children}</View>
      </View>
    );
}

const styles = StyleSheet.create({
    center: {
        ...StyleSheet.absoluteFillObject,
        alignItems: 'center',
        justifyContent: 'center',
    },
});
