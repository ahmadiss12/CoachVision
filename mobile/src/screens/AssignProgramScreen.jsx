import { Ionicons } from '@expo/vector-icons';
import { useLocalSearchParams, useRouter } from 'expo-router';
import React, { useCallback, useEffect, useState } from 'react';
import { FlatList, Pressable, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Card } from '@/src/components/Card';
import { PrimaryButton } from '@/src/components/PrimaryButton';
import { ScreenHeader } from '@/src/components/ScreenHeader';
import { assignProgram } from '@/src/services/api/programs';
import { listClients } from '@/src/services/api/trainer';
import { formatDate, toDate } from '@/src/services/format';
import { useAppState } from '@/src/state/app-state';
import { getThemeColors } from '@/src/theme/colors';

/** "Week 1 started Mon 30 Nov." (or "starts" when the Monday is still ahead). */
function startSentence(startDate) {
    const start = toDate(startDate);
    if (!start) {
        return 'The plan starts this week.';
    }
    const today = new Date();
    today.setHours(0, 0, 0, 0);
    const verb = start > today ? 'starts' : 'started';
    return `Week 1 ${verb} ${formatDate(start)}.`;
}

export function AssignProgramScreen() {
    const router = useRouter();
    const { programId, programName } = useLocalSearchParams();
    const { themeMode, ensureFreshAccessToken } = useAppState();
    const colors = getThemeColors(themeMode);
    const [clients, setClients] = useState([]);
    const [assigningId, setAssigningId] = useState(null);
    const [assigned, setAssigned] = useState(null);
    const [error, setError] = useState('');
    const [isLoading, setIsLoading] = useState(true);
    const [loadError, setLoadError] = useState('');

    const refresh = useCallback(async () => {
        setIsLoading(true);
        setLoadError('');
        try {
            setClients(await listClients().catch(async (err) => {
                if (err?.status !== 401 || !(await ensureFreshAccessToken())) throw err;
                return listClients();
            }));
        } catch (err) {
            setLoadError(err?.message || 'Could not load your clients.');
        } finally {
            setIsLoading(false);
        }
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    useEffect(() => {
        refresh();
    }, [refresh]);

    const assign = async (client) => {
        setAssigningId(client.clientId);
        setError('');
        try {
            const result = await assignProgram(programId, client.clientId);
            setAssigned({ clientName: client.displayName, startDate: result?.startDate ?? null });
        } catch (err) {
            setError(
                err?.message
                    ? `Could not assign the program to ${client.displayName}. ${err.message}`
                    : `Could not assign the program to ${client.displayName}. Try again.`,
            );
        } finally {
            setAssigningId(null);
        }
    };

    return (<SafeAreaView style={[styles.safe, { backgroundColor: colors.background }]}>
      <View style={styles.container}>
        <ScreenHeader
          showBack
          icon="person-add-outline"
          title="Assign program"
          subtitle={programName ? `Choose who trains "${programName}".` : 'Choose a client.'}
        />
        {error ? (
          <Text accessibilityRole="alert" style={[styles.error, { color: colors.danger }]}>{error}</Text>
        ) : null}
        {assigned ? (
          <Card style={[styles.doneCard, { borderColor: colors.success ?? colors.brandAlt }]}>
            <View style={styles.doneHeader}>
              <Ionicons name="checkmark-circle" size={26} color={colors.success ?? colors.brandAlt} />
              <Text accessibilityRole="alert" style={[styles.doneTitle, { color: colors.textPrimary }]}>
                Assigned to {assigned.clientName}
              </Text>
            </View>
            <Text style={[styles.doneText, { color: colors.textSecondary }]}>
              {[
                  startSentence(assigned.startDate),
                  programName ? `"${programName}" repeats until you assign a different program.` : null,
                  'Any previous plan was replaced.',
              ].filter(Boolean).join(' ')}
            </Text>
            <PrimaryButton
              title="Done"
              accessibilityRole="button"
              accessibilityLabel="Done"
              onPress={() => router.back()}
            />
          </Card>
        ) : loadError ? (
          <Card style={styles.emptyCard}>
            <Text accessibilityRole="alert" style={[styles.empty, { color: colors.danger }]}>{loadError}</Text>
            <PrimaryButton title="Try again" icon="refresh-outline" variant="secondary" onPress={refresh} />
          </Card>
        ) : isLoading ? (
          <Text style={[styles.empty, { color: colors.textSecondary }]}>Loading your clients…</Text>
        ) : clients.length === 0 ? (
          <Card style={styles.emptyCard}>
            <Ionicons name="people-outline" size={28} color={colors.textSecondary} />
            <Text style={[styles.empty, { color: colors.textSecondary }]}>
              No active clients — invite one first from the Invites tab.
            </Text>
          </Card>
        ) : (
          <FlatList
            data={clients}
            keyExtractor={(item) => item.clientId}
            contentContainerStyle={styles.list}
            showsVerticalScrollIndicator={false}
            renderItem={({ item }) => (
              <Pressable
                onPress={() => assign(item)}
                disabled={assigningId !== null}
                accessibilityRole="button"
                accessibilityLabel={`Assign to ${item.displayName}, ${item.email}`}
                accessibilityState={{ disabled: assigningId !== null, busy: assigningId === item.clientId }}
              >
                <Card style={styles.item}>
                  <View style={[styles.itemIcon, { backgroundColor: `${colors.brandAlt}22` }]}>
                    <Ionicons name="person-outline" size={20} color={colors.brandAlt} />
                  </View>
                  {/* One text block so the name and email read as separate words. */}
                  <Text style={styles.itemCopy}>
                    <Text style={[styles.itemTitle, { color: colors.textPrimary }]}>{item.displayName}</Text>
                    {'\n'}
                    <Text style={[styles.itemSub, { color: colors.textSecondary }]}>{item.email}</Text>
                  </Text>
                  {assigningId === item.clientId ? (
                    <Text style={[styles.assigning, { color: colors.brandAlt }]}>Assigning…</Text>
                  ) : (
                    <Ionicons name="arrow-forward-circle-outline" size={24} color={colors.brandAlt} />
                  )}
                </Card>
              </Pressable>
            )}
          />
        )}
      </View>
    </SafeAreaView>);
}

const styles = StyleSheet.create({
    safe: { flex: 1 },
    container: { flex: 1, padding: 20, gap: 14 },
    list: { gap: 10, paddingBottom: 24 },
    item: { flexDirection: 'row', alignItems: 'center', gap: 12 },
    itemIcon: {
        width: 44,
        height: 44,
        borderRadius: 8,
        alignItems: 'center',
        justifyContent: 'center',
    },
    itemCopy: { flex: 1, minWidth: 0 },
    itemTitle: { fontWeight: '900', fontSize: 15, textTransform: 'capitalize' },
    itemSub: { fontSize: 12, lineHeight: 20 },
    assigning: { fontSize: 12, fontWeight: '900' },
    error: { fontSize: 14, lineHeight: 20, fontWeight: '700' },
    doneCard: { gap: 12 },
    doneHeader: { flexDirection: 'row', alignItems: 'center', gap: 10 },
    doneTitle: { flex: 1, fontSize: 18, fontWeight: '900' },
    doneText: { fontSize: 14, lineHeight: 20, fontWeight: '600' },
    emptyCard: { alignItems: 'center', gap: 10, paddingVertical: 28 },
    empty: { textAlign: 'center', lineHeight: 20 },
});
