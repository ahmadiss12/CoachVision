import { Ionicons } from '@expo/vector-icons';
import { useFocusEffect, useRouter } from 'expo-router';
import React, { useCallback, useState } from 'react';
import { FlatList, Pressable, RefreshControl, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Card } from '@/src/components/Card';
import { LockedNotice } from '@/src/components/LockedNotice';
import { PrimaryButton } from '@/src/components/PrimaryButton';
import { ScreenHeader } from '@/src/components/ScreenHeader';
import { TrainerDashboardCard } from '@/src/components/TrainerDashboardCard';
import { listClients } from '@/src/services/api/trainer';
import { isScored } from '@/src/services/fatigue-plan';
import { formatDate, toDate } from '@/src/services/format';
import { useAppState } from '@/src/state/app-state';
import { usePlan } from '@/src/state/use-plan';
import { getThemeColors } from '@/src/theme/colors';

function daysAgo(value, now = new Date()) {
    const date = toDate(value);
    if (!date) {
        return null;
    }
    const startOf = (d) => new Date(d.getFullYear(), d.getMonth(), d.getDate());
    return Math.round((startOf(now) - startOf(date)) / 86400000);
}

/** "Last workout yesterday · 3 this week · avg 74" or "No workouts yet · linked Tue 1 Dec". */
function describeClientActivity(client, now = new Date()) {
    if (!client.lastWorkoutAt) {
        return `No workouts yet · linked ${formatDate(client.linkedAt, now)}`;
    }
    const ago = daysAgo(client.lastWorkoutAt, now);
    const when = ago === 0 ? 'today' : ago === 1 ? 'yesterday' : formatDate(client.lastWorkoutAt, now);
    const parts = [`Last workout ${when}`, `${client.workoutsLast7Days ?? 0} this week`];
    if (isScored(client.avgFormScore7d)) {
        parts.push(`avg ${Math.round(client.avgFormScore7d)}`);
    }
    return parts.join(' · ');
}

const needsAttention = (client) => !(Number(client.workoutsLast7Days) > 0);

/** Clients without a workout this week first; within each group, longest since they last trained first
 * (someone who never trained counts from the day they linked). */
function sortClientsForAttention(clients) {
    const since = (c) => toDate(c.lastWorkoutAt ?? c.linkedAt)?.getTime() ?? 0;
    return [...clients].sort((a, b) => {
        const flag = Number(needsAttention(b)) - Number(needsAttention(a));
        return flag !== 0 ? flag : since(a) - since(b);
    });
}

export function TrainerClientsScreen() {
    const router = useRouter();
    const { themeMode, ensureFreshAccessToken } = useAppState();
    const { limits, planForHigherLimit } = usePlan();
    const colors = getThemeColors(themeMode);
    const [clients, setClients] = useState([]);
    const [isLoading, setIsLoading] = useState(false);
    const [error, setError] = useState(null);

    const refresh = useCallback(async () => {
        setIsLoading(true);
        setError(null);
        try {
            setClients(await listClients());
        } catch (err) {
            if (err?.status === 401 && (await ensureFreshAccessToken())) {
                try {
                    setClients(await listClients());
                } catch (retryErr) {
                    setError(retryErr?.message || 'Failed to load clients.');
                }
            } else {
                setError(err?.message || 'Failed to load clients.');
            }
        } finally {
            setIsLoading(false);
        }
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    // Tabs stay mounted, so reload whenever the tab is shown again.
    useFocusEffect(
        useCallback(() => {
            refresh();
        }, [refresh]),
    );

    const sorted = sortClientsForAttention(clients);
    const quietCount = clients.filter(needsAttention).length;
    const subtitle = clients.length === 0
        ? 'No active clients'
        : `${limits.maxClients == null
            ? `${clients.length} active ${clients.length === 1 ? 'client' : 'clients'}`
            : `${clients.length} of ${limits.maxClients} active clients`}${quietCount > 0 ? ` · ${quietCount} without a workout this week` : ''}`;

    return (<SafeAreaView edges={['top', 'left', 'right']} role="main" style={[styles.safe, { backgroundColor: colors.background }]}>
      <View style={styles.container}>
        <ScreenHeader
          icon="people-outline"
          title="My clients"
          subtitle={subtitle}
        />
        {limits.maxClients != null && clients.length >= limits.maxClients ? (
          <LockedNotice
            plan={planForHigherLimit('maxClients')}
            title="Client limit reached"
            message="Your current clients stay. Upgrade to coach more."
          />
        ) : null}
        {error ? (
          <Card style={styles.emptyCard}>
            <Ionicons name="cloud-offline-outline" size={28} color={colors.danger} />
            <Text style={[styles.empty, { color: colors.danger }]}>{error}</Text>
            <PrimaryButton icon="refresh-outline" title="Try again" variant="secondary" onPress={refresh} style={styles.retryButton}/>
          </Card>
        ) : null}
        {!error && clients.length === 0 && !isLoading ? (
          <Card style={styles.emptyCard}>
            <View style={[styles.emptyIcon, { backgroundColor: colors.surfaceAlt }]}>
              <Ionicons name="people-outline" size={28} color={colors.textSecondary} />
            </View>
            <Text style={[styles.emptyTitle, { color: colors.textPrimary }]}>No clients yet</Text>
            <Text style={[styles.empty, { color: colors.textSecondary }]}>
              Create an invite code in the Invites tab and share it with your client.
            </Text>
            <View style={[styles.emptyDivider, { backgroundColor: colors.border }]} />
            <TrainerDashboardCard compact />
          </Card>
        ) : (
          <FlatList
            data={sorted}
            keyExtractor={(item) => item.clientId}
            refreshControl={<RefreshControl refreshing={isLoading} onRefresh={refresh} tintColor={colors.brandAlt} />}
            contentContainerStyle={styles.list}
            showsVerticalScrollIndicator={false}
            renderItem={({ item }) => {
                const quiet = needsAttention(item);
                const activity = describeClientActivity(item);
                return (
                  <Card style={styles.item}>
                    <Pressable
                      accessibilityRole="button"
                      accessibilityHint="Opens their workouts"
                      onPress={() =>
                        router.push({
                          pathname: '/(app)/client-sessions',
                          params: { clientId: item.clientId, clientName: item.displayName },
                        })
                      }
                      style={({ pressed }) => [styles.itemMain, { opacity: pressed ? 0.8 : 1 }]}
                    >
                      <View
                        style={[styles.itemIcon, { backgroundColor: quiet ? `${colors.warning}22` : `${colors.brandAlt}22` }]}
                        accessible={quiet}
                        accessibilityRole={quiet ? 'image' : undefined}
                        accessibilityLabel={quiet ? 'No workout this week' : undefined}
                      >
                        <Ionicons
                          name={quiet ? 'alert-circle-outline' : 'person-outline'}
                          size={22}
                          color={quiet ? colors.warning : colors.brandAlt}
                        />
                      </View>
                      <View style={styles.itemCopy}>
                        <Text style={[styles.itemTitle, { color: colors.textPrimary }]}>{item.displayName}</Text>
                        <Text style={[styles.itemSub, { color: colors.textSecondary }]} numberOfLines={1}>{item.email}</Text>
                        <Text style={[styles.itemActivity, { color: quiet ? colors.textPrimary : colors.textSecondary }]}>
                          {activity}
                        </Text>
                      </View>
                    </Pressable>
                    <Pressable
                      accessibilityRole="button"
                      accessibilityLabel={`Message ${item.displayName}`}
                      onPress={() =>
                        router.push({
                          pathname: '/(app)/chat',
                          params: { partnerId: item.clientId, partnerName: item.displayName },
                        })
                      }
                      style={({ pressed }) => [
                        styles.chatButton,
                        { backgroundColor: `${colors.brandAlt}1A`, borderColor: colors.border, opacity: pressed ? 0.8 : 1 },
                      ]}
                    >
                      <Ionicons name="chatbubbles-outline" size={24} color={colors.brandAlt} />
                    </Pressable>
                  </Card>
                );
            }}
          />
        )}
      </View>
    </SafeAreaView>);
}

const styles = StyleSheet.create({
    retryButton: { alignSelf: 'stretch', marginTop: 4 },
    safe: { flex: 1 },
    container: { flex: 1, padding: 20, gap: 14 },
    list: { gap: 10, paddingBottom: 24 },
    item: { flexDirection: 'row', alignItems: 'center', gap: 10 },
    itemMain: { flex: 1, minWidth: 0, flexDirection: 'row', alignItems: 'center', gap: 12, minHeight: 56 },
    itemActivity: { fontSize: 13, fontWeight: '700', marginTop: 4, lineHeight: 18 },
    chatButton: {
        width: 56,
        height: 56,
        borderRadius: 10,
        borderWidth: 1,
        alignItems: 'center',
        justifyContent: 'center',
    },
    itemIcon: {
        width: 44,
        height: 44,
        borderRadius: 8,
        alignItems: 'center',
        justifyContent: 'center',
    },
    itemCopy: { flex: 1, minWidth: 0 },
    itemTitle: { fontWeight: '900', fontSize: 16, textTransform: 'capitalize' },
    itemSub: { fontSize: 12, marginTop: 2 },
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
    emptyDivider: { height: StyleSheet.hairlineWidth, alignSelf: 'stretch', marginVertical: 4 },
});
