import { Ionicons } from '@expo/vector-icons';
import React, { useEffect, useMemo, useState } from 'react';
import { FlatList, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Card } from '@/src/components/Card';
import { Input } from '@/src/components/Input';
import { LockedNotice } from '@/src/components/LockedNotice';
import { MetricTile } from '@/src/components/MetricTile';
import { PrimaryButton } from '@/src/components/PrimaryButton';
import { ScreenHeader } from '@/src/components/ScreenHeader';
import { formatDate, toDate } from '@/src/services/format';
import { toPlainDigits } from '@/src/services/number-input';
import { useAppState } from '@/src/state/app-state';
import { usePlan } from '@/src/state/use-plan';
import { getThemeColors } from '@/src/theme/colors';

function toNumber(text) {
    const value = Number(text);
    return Number.isFinite(value) ? value : 0;
}

/** Today as "YYYY-MM-DD" in the phone's own time zone. */
function localIsoDay(now = new Date()) {
    const pad = (n) => String(n).padStart(2, '0');
    return `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`;
}

/** "2026-11-23" as a date, or null when there is no such day ("2026-13-45"). */
function parseDay(text) {
    const date = /^\d{4}-\d{2}-\d{2}$/.test(text) ? toDate(text) : null;
    return date && localIsoDay(date) === text ? date : null;
}

export function BodyProgressScreen() {
    const { bodyMetrics, profile, saveProfile, addBodyMetricEntry, loadBodyMetrics, themeMode } = useAppState();
    const { can, planForFeature } = usePlan();
    const tracksBodyFat = can('body_progress');
    const colors = getThemeColors(themeMode);
    const [weightKg, setWeightKg] = useState(String(profile?.weightKg ?? ''));
    const [bodyFatPercent, setBodyFatPercent] = useState(String(profile?.bodyFatPercent ?? ''));
    const [date, setDate] = useState(localIsoDay());
    const latest = bodyMetrics[0];
    const oldest = bodyMetrics[bodyMetrics.length - 1];
    const deltaWeight = useMemo(() => {
        if (!latest || !oldest || bodyMetrics.length < 2)
            return 0;
        return Number((latest.weightKg - oldest.weightKg).toFixed(1));
    }, [latest, oldest, bodyMetrics.length]);
    const deltaBodyFat = useMemo(() => {
        if (!latest || !oldest || bodyMetrics.length < 2)
            return 0;
        return Number((latest.bodyFatPercent - oldest.bodyFatPercent).toFixed(1));
    }, [latest, oldest, bodyMetrics.length]);
    const [notice, setNotice] = useState('');
    const [isSaving, setIsSaving] = useState(false);
    const addEntry = async () => {
        setNotice('');
        const weight = toNumber(weightKg);
        const fat = toNumber(bodyFatPercent);
        if (weight < 20 || weight > 400) {
            setNotice('Enter a weight between 20 and 400 kg.');
            return;
        }
        if (!tracksBodyFat || !bodyFatPercent.trim()) {
            try {
                await saveProfile({ weightKg: weight });
                setNotice('Profile weight updated. History requires both measurements.');
            } catch (error) {
                setNotice(error?.message || 'Could not save your weight.');
            }
            return;
        }
        if (fat < 1 || fat > 70) {
            setNotice('Enter body fat between 1% and 70% or leave it blank.');
            return;
        }
        const day = date.trim() || localIsoDay();
        if (!parseDay(day)) {
            setNotice('Enter a real date, for example 2026-11-23.');
            return;
        }
        if (day > localIsoDay()) {
            setNotice("The date can't be in the future.");
            return;
        }
        setIsSaving(true);
        const problem = await addBodyMetricEntry({ weightKg: weight, bodyFatPercent: fat, date: day });
        setIsSaving(false);
        setNotice(problem ?? 'Check-in added.');
    };
    useEffect(() => {
        loadBodyMetrics();
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);
    const pickedDate = parseDay(date.trim());
    const header = (
      <View style={styles.header}>
        <ScreenHeader showBack icon="analytics-outline" title="Body progress" subtitle="Weight and body composition check-ins." />

        <Card style={styles.formCard}>
          <Input
            icon="calendar-outline"
            label="Date"
            value={date}
            keyboardType="numbers-and-punctuation"
            onChangeText={(text) => setDate(toPlainDigits(text))}
            placeholder="YYYY-MM-DD"
            hint={pickedDate ? formatDate(pickedDate) : 'Year-month-day, for example 2026-11-23'}
          />
          <Input icon="scale-outline" label="Weight (kg)" value={weightKg} keyboardType="numeric" placeholder="e.g. 72" onChangeText={setWeightKg}/>
          {tracksBodyFat ? (
            <Input icon="water-outline" label="Body fat (%)" value={bodyFatPercent} keyboardType="numeric" placeholder="e.g. 18" onChangeText={setBodyFatPercent}/>
          ) : null}
          {notice ? <Text accessibilityRole="alert" style={{ color: colors.textPrimary }}>{notice}</Text> : null}
          <PrimaryButton icon="add-circle-outline" title={tracksBodyFat && bodyFatPercent.trim() ? 'Add entry' : 'Update profile weight'} accessibilityRole="button" busy={isSaving} onPress={addEntry}/>
        </Card>

        <View style={styles.summaryGrid}>
          <MetricTile
            icon={deltaWeight < 0 ? 'trending-down-outline' : 'trending-up-outline'}
            label="Weight change"
            value={bodyMetrics.length < 2 ? '—' : `${deltaWeight >= 0 ? '+' : ''}${deltaWeight} kg`}
            tone={deltaWeight < 0 ? 'success' : deltaWeight > 0 ? 'danger' : 'brand'}
          />
          {tracksBodyFat ? (
            <MetricTile
              icon={deltaBodyFat < 0 ? 'trending-down-outline' : 'trending-up-outline'}
              label="Body fat change"
              value={bodyMetrics.length < 2 ? '—' : `${deltaBodyFat >= 0 ? '+' : ''}${deltaBodyFat}%`}
              tone={deltaBodyFat < 0 ? 'success' : deltaBodyFat > 0 ? 'danger' : 'brand'}
            />
          ) : null}
        </View>
        {tracksBodyFat ? null : (
          <LockedNotice
            plan={planForFeature('body_progress')}
            message="Track body fat alongside your weight and see how it changes."
          />
        )}

        <View style={styles.listHeader}>
          <Ionicons name="list-outline" size={18} color={colors.brandAlt} />
          <Text style={[styles.listTitle, { color: colors.textPrimary }]} accessibilityRole="header">History</Text>
        </View>
      </View>
    );
    // One list for the whole page: the form and summary are its header.
    return (<SafeAreaView role="main" style={[styles.safe, { backgroundColor: colors.background }]}>
      <FlatList
        data={bodyMetrics}
        keyExtractor={(item) => item.id}
        ListHeaderComponent={header}
        ListEmptyComponent={(
          <Card style={styles.emptyCard}>
            <Ionicons name="clipboard-outline" size={28} color={colors.textSecondary} />
            <Text style={[styles.emptyText, { color: colors.textSecondary }]}>
              No entries yet. Add your first check-in above.
            </Text>
          </Card>
        )}
        contentContainerStyle={styles.listContent}
        keyboardShouldPersistTaps="handled"
        automaticallyAdjustKeyboardInsets
        showsVerticalScrollIndicator={false}
        renderItem={({ item, index }) => {
            const previous = bodyMetrics[index + 1];
            const deltaWeightRow = previous ? Number((item.weightKg - previous.weightKg).toFixed(1)) : null;
            const deltaBodyFatRow = previous
                ? Number((item.bodyFatPercent - previous.bodyFatPercent).toFixed(1))
                : null;
            return (<ProgressItem
              item={item}
              deltaWeightRow={deltaWeightRow}
              deltaBodyFatRow={deltaBodyFatRow}
              showBodyFat={tracksBodyFat}
              colors={colors}
            />);
        }}
      />
    </SafeAreaView>);
}

function ProgressItem({ item, deltaWeightRow, deltaBodyFatRow, showBodyFat, colors }) {
    const weightColor = deltaWeightRow === null
        ? colors.textSecondary
        : deltaWeightRow < 0
            ? colors.success
            : deltaWeightRow > 0
                ? colors.danger
                : colors.textSecondary;
    const bodyFatColor = deltaBodyFatRow === null
        ? colors.textSecondary
        : deltaBodyFatRow < 0
            ? colors.success
            : deltaBodyFatRow > 0
                ? colors.danger
                : colors.textSecondary;
    return (
      <Card style={styles.itemCard}>
        <View style={styles.itemHeader}>
          <View style={[styles.itemIcon, { backgroundColor: colors.surfaceAlt }]}>
            <Ionicons name="calendar-outline" size={18} color={colors.brandAlt} />
          </View>
          <View style={styles.itemCopy}>
            <Text style={[styles.itemDate, { color: colors.textPrimary }]}>{formatDate(item.date)}</Text>
            <Text style={[styles.itemMeta, { color: colors.textSecondary }]}>
              {showBodyFat ? `${item.weightKg} kg | ${item.bodyFatPercent}%` : `${item.weightKg} kg`}
            </Text>
          </View>
        </View>
        <View style={styles.deltaRow}>
          <DeltaBadge color={weightColor} text={deltaWeightRow === null ? 'Weight --' : `Weight ${deltaWeightRow >= 0 ? '+' : ''}${deltaWeightRow} kg`} />
          {showBodyFat ? (
            <DeltaBadge color={bodyFatColor} text={deltaBodyFatRow === null ? 'Body fat --' : `Body fat ${deltaBodyFatRow >= 0 ? '+' : ''}${deltaBodyFatRow}%`} />
          ) : null}
        </View>
      </Card>
    );
}

function DeltaBadge({ color, text }) {
    return (
      <Text style={[styles.deltaBadge, { color, borderColor: color }]}>{text}</Text>
    );
}

const styles = StyleSheet.create({
    safe: { flex: 1 },
    header: { gap: 12, marginBottom: 4 },
    formCard: { gap: 12 },
    summaryGrid: { flexDirection: 'row', gap: 10 },
    listHeader: { flexDirection: 'row', alignItems: 'center', gap: 8, marginTop: 2 },
    listTitle: { fontSize: 17, fontWeight: '900' },
    emptyCard: { alignItems: 'center', gap: 10 },
    emptyText: { textAlign: 'center', lineHeight: 20 },
    listContent: { gap: 8, padding: 20, paddingBottom: 32 },
    itemCard: { gap: 10 },
    itemHeader: { flexDirection: 'row', alignItems: 'center', gap: 10 },
    itemIcon: {
        width: 38,
        height: 38,
        borderRadius: 8,
        alignItems: 'center',
        justifyContent: 'center',
    },
    itemCopy: { flex: 1, minWidth: 0 },
    itemDate: { fontWeight: '900' },
    itemMeta: { marginTop: 2, fontWeight: '700' },
    deltaRow: { flexDirection: 'row', gap: 8, flexWrap: 'wrap' },
    deltaBadge: {
        borderWidth: 1,
        borderRadius: 8,
        paddingHorizontal: 8,
        paddingVertical: 5,
        fontSize: 12,
        fontWeight: '900',
    },
});
