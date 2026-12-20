import { Ionicons } from '@expo/vector-icons';
import { useFocusEffect, useRouter } from 'expo-router';
import React, { useCallback, useRef, useState } from 'react';
import { FlatList, RefreshControl, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Card } from '@/src/components/Card';
import { LockedNotice } from '@/src/components/LockedNotice';
import { PrimaryButton } from '@/src/components/PrimaryButton';
import { ScreenHeader } from '@/src/components/ScreenHeader';
import { describeTrainingDays, listPrograms } from '@/src/services/api/programs';
import { useAppState } from '@/src/state/app-state';
import { usePlan } from '@/src/state/use-plan';
import { getThemeColors } from '@/src/theme/colors';

export function TrainerProgramsScreen() {
    const router = useRouter();
    const { themeMode, ensureFreshAccessToken } = useAppState();
    const { limits, planForHigherLimit } = usePlan();
    const colors = getThemeColors(themeMode);
    const [programs, setPrograms] = useState([]);
    const [isLoading, setIsLoading] = useState(true);
    const latestRequest = useRef(0);
    const [loadError, setLoadError] = useState(null);

    const refresh = useCallback(async () => {
        const request = ++latestRequest.current;
        setIsLoading(true);
        setLoadError(null);
        try {
            const rows = await listPrograms().catch(async (error) => {
                if (error?.status !== 401 || !(await ensureFreshAccessToken())) throw error;
                return listPrograms();
            });
            if (request === latestRequest.current) setPrograms(rows);
        } catch (error) {
            if (request === latestRequest.current) setLoadError(error?.message || 'Could not load programs.');
        } finally {
            if (request === latestRequest.current) setIsLoading(false);
        }
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    useFocusEffect(
        useCallback(() => {
            refresh();
        }, [refresh]),
    );

    // Only once the list has loaded, so the button does not flash away.
    const atProgramLimit = limits.maxPrograms != null && !isLoading && programs.length >= limits.maxPrograms;

    return (<SafeAreaView edges={['top', 'left', 'right']} style={[styles.safe, { backgroundColor: colors.background }]}>
      <View style={styles.container}>
        <ScreenHeader
          icon="reader-outline"
          title="Programs"
          subtitle="Build training plans and assign them to clients."
        />
        {atProgramLimit ? (
          <LockedNotice
            plan={planForHigherLimit('maxPrograms')}
            title={`Your plan includes ${limits.maxPrograms} ${limits.maxPrograms === 1 ? 'program' : 'programs'}`}
            message="Your existing programs stay. Upgrade to build more."
          />
        ) : (
          <PrimaryButton
            icon="add-circle-outline"
            title="New program"
            accessibilityRole="button"
            accessibilityLabel="New program"
            onPress={() => router.push('/(app)/program-builder')}
          />
        )}
        {loadError ? (
          <Card style={styles.emptyCard}>
            <Text accessibilityRole="alert" style={[styles.empty, { color: colors.danger }]}>{loadError}</Text>
            <PrimaryButton title="Try again" icon="refresh-outline" variant="secondary" onPress={refresh}/>
          </Card>
        ) : null}
        {programs.length === 0 && !isLoading && !loadError ? (
          <Card style={styles.emptyCard}>
            <View style={[styles.emptyIcon, { backgroundColor: colors.surfaceAlt }]}>
              <Ionicons name="reader-outline" size={28} color={colors.textSecondary} />
            </View>
            <Text style={[styles.emptyTitle, { color: colors.textPrimary }]}>No programs yet</Text>
            <Text style={[styles.empty, { color: colors.textSecondary }]}>
              Create your first training program, then assign it to a client.
            </Text>
          </Card>
        ) : (
          <FlatList
            data={programs}
            keyExtractor={(item) => item.id}
            refreshControl={<RefreshControl refreshing={isLoading} onRefresh={refresh} tintColor={colors.brandAlt} />}
            contentContainerStyle={styles.list}
            showsVerticalScrollIndicator={false}
            renderItem={({ item }) => {
                const exerciseCount = item.days.reduce((sum, day) => sum + day.exercises.length, 0);
                const trainingDays = describeTrainingDays(item);
                return (
                  <Card style={styles.item}>
                    <View style={styles.itemHeader}>
                      <View style={[styles.itemIcon, { backgroundColor: `${colors.brandAlt}22` }]}>
                        <Ionicons name="reader-outline" size={20} color={colors.brandAlt} />
                      </View>
                      <View style={styles.itemCopy}>
                        <Text style={[styles.itemTitle, { color: colors.textPrimary }]}>{item.name}</Text>
                        <Text style={[styles.itemSub, { color: colors.textSecondary }]}>
                          {item.weeks} week{item.weeks > 1 ? 's' : ''} · {exerciseCount} exercise{exerciseCount === 1 ? '' : 's'}
                        </Text>
                      </View>
                    </View>
                    <View style={styles.daysRow}>
                      <Ionicons name="calendar-outline" size={16} color={colors.textSecondary} />
                      <Text style={[styles.daysText, { color: colors.textPrimary }]}>{trainingDays}</Text>
                    </View>
                    <View style={styles.actions}>
                      <PrimaryButton
                        icon="create-outline"
                        title="Edit"
                        variant="secondary"
                        accessibilityRole="button"
                        accessibilityLabel={`Edit ${item.name}`}
                        style={styles.editButton}
                        onPress={() =>
                          router.push({ pathname: '/(app)/program-builder', params: { programId: item.id } })
                        }
                      />
                      <PrimaryButton
                        icon="person-add-outline"
                        title="Assign to client"
                        variant="secondary"
                        accessibilityRole="button"
                        accessibilityLabel={`Assign to client: ${item.name}`}
                        style={styles.assignButton}
                        onPress={() =>
                          router.push({
                            pathname: '/(app)/assign-program',
                            params: { programId: item.id, programName: item.name },
                          })
                        }
                      />
                    </View>
                  </Card>
                );
            }}
          />
        )}
      </View>
    </SafeAreaView>);
}

const styles = StyleSheet.create({
    safe: { flex: 1 },
    container: { flex: 1, padding: 20, gap: 14 },
    list: { gap: 10, paddingBottom: 24 },
    item: { gap: 12 },
    itemHeader: { flexDirection: 'row', alignItems: 'center', gap: 12 },
    itemIcon: {
        width: 44,
        height: 44,
        borderRadius: 8,
        alignItems: 'center',
        justifyContent: 'center',
    },
    itemCopy: { flex: 1, minWidth: 0 },
    itemTitle: { fontWeight: '900', fontSize: 16 },
    itemSub: { fontSize: 12, marginTop: 2 },
    daysRow: { flexDirection: 'row', alignItems: 'center', gap: 8 },
    daysText: { flex: 1, fontSize: 14, fontWeight: '800' },
    actions: { flexDirection: 'row', gap: 10 },
    editButton: { flex: 1 },
    assignButton: { flex: 2 },
    emptyCard: { alignItems: 'center', gap: 10, paddingVertical: 28 },
    emptyIcon: {
        width: 58,
        height: 58,
        borderRadius: 8,
        alignItems: 'center',
        justifyContent: 'center',
    },
    emptyTitle: { fontSize: 18, fontWeight: '900' },
    empty: { textAlign: 'center', lineHeight: 20 },
});
