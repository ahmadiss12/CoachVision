import { confirmAction, showMessage } from '@/src/services/dialogs';
import { Ionicons } from '@expo/vector-icons';
import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { FlatList, Pressable, RefreshControl, StyleSheet, Text, TextInput, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Card } from '@/src/components/Card';
import { PrimaryButton } from '@/src/components/PrimaryButton';
import { ScreenHeader } from '@/src/components/ScreenHeader';
import { changeUserRole, deleteUser, getPlatformStats, listAllUsers } from '@/src/services/api/admin';
import { listChatReports, moderateReport } from '@/src/services/api/chat';
import { formatDate } from '@/src/services/format';
import { useAppState } from '@/src/state/app-state';
import { getThemeColors } from '@/src/theme/colors';

const ROLES = [
    { id: 'client', label: 'Client' },
    { id: 'trainer', label: 'Trainer' },
    { id: 'admin', label: 'Admin' },
];

const ROLE_ICONS = {
    client: 'fitness-outline',
    trainer: 'clipboard-outline',
    admin: 'shield-checkmark-outline',
};

export function AdminUsersScreen() {
    const { themeMode, authUser, ensureFreshAccessToken } = useAppState();
    const colors = getThemeColors(themeMode);
    const [users, setUsers] = useState([]);
    const [stats, setStats] = useState(null);
    const [query, setQuery] = useState('');
    const [isLoading, setIsLoading] = useState(false);
    const [error, setError] = useState(null);

    const [reports, setReports] = useState(null);
    const [reviewing, setReviewing] = useState(false);

    const roleColors = {
        client: colors.brandAlt,
        trainer: colors.success,
        admin: colors.warning ?? colors.danger,
    };

    const withAuthRetry = useCallback(async (call) => {
        try {
            return await call();
        } catch (err) {
            if (err?.status === 401 && (await ensureFreshAccessToken())) {
                return call();
            }
            throw err;
        }
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    const loadReports = async () => {
        setReviewing(true);
        try {
            const rows = await withAuthRetry(listChatReports);
            setReports(rows.filter((row) => row.status === 'pending'));
        } catch (err) {
            showMessage('Could not load chat reports', err.message);
        } finally {
            setReviewing(false);
        }
    };

    const review = (report, action, label) => confirmAction(
        `${label}?`,
        action === 'ban' ? 'This removes the message and disables chat for its sender.' : report.body,
        label,
        async () => {
            setReviewing(true);
            try {
                await withAuthRetry(() => moderateReport(report.id, action));
                setReports((rows) => rows.filter((row) => row.id !== report.id));
                await loadReports();
            } catch (err) {
                showMessage('Could not review report', err.message);
                setReviewing(false);
            }
        },
    );

    const refresh = useCallback(async () => {
        setIsLoading(true);
        setError(null);
        try {
            const [userRows, statRow] = await Promise.all([
                withAuthRetry(() => listAllUsers()),
                withAuthRetry(() => getPlatformStats()).catch(() => null),
            ]);
            setUsers(userRows);
            setStats(statRow);
        } catch (err) {
            setError(err?.message || 'Failed to load users.');
        } finally {
            setIsLoading(false);
        }
    }, [withAuthRetry]);

    useEffect(() => {
        refresh();
    }, [refresh]);

    const visibleUsers = useMemo(() => {
        const needle = query.trim().toLowerCase();
        if (!needle) {
            return users;
        }
        return users.filter(
            (user) =>
                user.email.toLowerCase().includes(needle) ||
                user.displayName.toLowerCase().includes(needle) ||
                user.role.includes(needle),
        );
    }, [users, query]);

    const [openId, setOpenId] = useState(null);

    const applyRole = async (user, role) => {
        try {
            const updated = await withAuthRetry(() => changeUserRole(user.id, role));
            // Update the row in place from the server response — no full reload needed.
            setUsers((prev) => prev.map((u) => (u.id === updated.id ? updated : u)));
            withAuthRetry(() => getPlatformStats()).then(setStats).catch(() => undefined);
        } catch (err) {
            showMessage('Could not change the role', err?.message || 'Please try again.');
        }
    };

    const chooseRole = (user, role) => {
        if (role === user.role || user.id === authUser?.id) {
            return;
        }
        if (user.role === 'trainer') {
            confirmAction(
                `Make ${user.displayName} a ${role}?`,
                'They will stop being a trainer and lose access to all their clients.',
                `Make ${role}`,
                () => applyRole(user, role),
            );
            return;
        }
        applyRole(user, role);
    };

    const confirmDelete = (user) => {
        if (user.id === authUser?.id) {
            return;
        }
        confirmAction(
            `Delete ${user.displayName}?`,
            'This permanently removes the account and all its data: workouts, body check-ins and coaching links. This cannot be undone.',
            'Delete forever',
            async () => {
                try {
                    await withAuthRetry(() => deleteUser(user.id));
                    setUsers((prev) => prev.filter((u) => u.id !== user.id));
                    setOpenId(null);
                    withAuthRetry(() => getPlatformStats()).then(setStats).catch(() => undefined);
                } catch (err) {
                    showMessage('Could not delete the user', err?.message || 'Please try again.');
                }
            },
        );
    };

    return (<SafeAreaView edges={['top', 'left', 'right']} role="main" style={[styles.safe, { backgroundColor: colors.background }]}>
      <View style={styles.container}>
        <ScreenHeader
          icon="shield-checkmark-outline"
          title="User management"
          subtitle={`${users.length} registered ${users.length === 1 ? 'user' : 'users'}`}
        />

        {stats ? (
          <View style={styles.statsRow}>
            <StatPill icon="people-outline" label="Clients" value={stats.clients} colors={colors} tint={colors.brandAlt} />
            <StatPill icon="clipboard-outline" label="Trainers" value={stats.trainers} colors={colors} tint={colors.success} />
            <StatPill icon="barbell-outline" label="Workouts" value={stats.completedSessions} colors={colors} tint={colors.warning ?? colors.danger} />
            <StatPill icon="flash-outline" label="Last 7d" value={stats.sessionsLast7d} colors={colors} tint={colors.brandAlt} />
          </View>
        ) : null}

        <View style={[styles.searchBox, { backgroundColor: colors.surface, borderColor: colors.border }]}>
          <Ionicons name="search-outline" size={18} color={colors.textSecondary} />
          <TextInput
            style={[styles.searchInput, { color: colors.textPrimary }]}
            value={query}
            onChangeText={setQuery}
            placeholder="Search by name, email, or role"
            placeholderTextColor={colors.textSecondary}
            autoCapitalize="none"
            autoCorrect={false}
            accessibilityLabel="Search users"
          />
          {query ? (
            <Pressable
              accessibilityRole="button"
              accessibilityLabel="Clear search"
              onPress={() => setQuery('')}
              style={styles.clearButton}
            >
              <Ionicons name="close-circle" size={20} color={colors.textSecondary} />
            </Pressable>
          ) : null}
        </View>

        {error ? (
          <Card style={styles.emptyCard}>
            <Ionicons name="cloud-offline-outline" size={28} color={colors.danger} />
            <Text style={[styles.empty, { color: colors.danger }]}>{error}</Text>
            <PrimaryButton icon="refresh-outline" title="Try again" variant="secondary" onPress={refresh} style={styles.retryButton}/>
          </Card>
        ) : (
          <FlatList
            ListHeaderComponent={
              <View style={{ gap: 10 }}>
                <PrimaryButton
                  title={reports ? 'Refresh chat reports' : 'Review chat reports'}
                  variant="secondary" busy={reviewing} onPress={loadReports}
                />
                {reports && <PrimaryButton title="Hide reports" variant="ghost" disabled={reviewing} onPress={() => setReports(null)} />}
                {reports?.length === 0 && <Text style={{ color: colors.textSecondary }}>No pending reports.</Text>}
                {reports?.map((report) => (
                  <Card key={report.id} style={{ gap: 8 }}>
                    <Text style={{ color: colors.textSecondary }}>
                      {formatDate(report.createdAt)} · From {users.find((u) => u.id === report.senderId)?.email || report.senderId}
                    </Text>
                    <Text style={{ color: colors.textPrimary }}>{report.body}</Text>
                    <Text style={{ color: colors.textPrimary }}>Reason — {report.reason}</Text>
                    {[['dismiss', 'Dismiss report'], ['remove', 'Remove message'], ['ban', 'Ban sender from chat']].map(([action, label]) => (
                      <PrimaryButton key={action} title={label} variant={action === 'ban' ? 'danger' : 'secondary'}
                        disabled={reviewing} onPress={() => review(report, action, label)} />
                    ))}
                  </Card>
                ))}
              </View>
            }
            data={visibleUsers}
            keyExtractor={(item) => item.id}
            refreshControl={<RefreshControl refreshing={isLoading} onRefresh={refresh} tintColor={colors.brandAlt} />}
            contentContainerStyle={styles.list}
            showsVerticalScrollIndicator={false}
            renderItem={({ item }) => {
                const isMe = item.id === authUser?.id;
                const isOpen = openId === item.id;
                const tint = roleColors[item.role] ?? colors.brandAlt;
                return (
                  <Card style={styles.item}>
                    <Pressable
                      accessibilityRole="button"
                      accessibilityState={{ expanded: isOpen }}
                      aria-expanded={isOpen}
                      onPress={() => setOpenId(isOpen ? null : item.id)}
                      style={({ pressed }) => [styles.itemRow, { opacity: pressed ? 0.8 : 1 }]}
                    >
                      <View style={[styles.itemIcon, { backgroundColor: `${tint}22` }]}>
                        <Ionicons name={ROLE_ICONS[item.role] ?? 'person-outline'} size={20} color={tint} />
                      </View>
                      <View style={styles.itemCopy}>
                        <Text style={[styles.itemTitle, { color: colors.textPrimary }]}>
                          {item.displayName}
                          {isMe ? '  (you)' : ''}
                        </Text>
                        <Text style={[styles.itemSub, { color: colors.textSecondary }]} numberOfLines={1} ellipsizeMode="middle">{item.email}</Text>
                        <Text style={[styles.itemSub, { color: colors.textSecondary }]}>
                          <Text style={[styles.roleInline, { color: colors.textPrimary }]}>{ROLES.find((r) => r.id === item.role)?.label ?? item.role}</Text>
                          {` · Joined ${formatDate(item.createdAt)}`}
                        </Text>
                      </View>
                      <View style={styles.manage}>
                        <Text style={[styles.manageText, { color: colors.brandAlt }]}>Manage</Text>
                        <Ionicons name={isOpen ? 'chevron-up' : 'chevron-down'} size={16} color={colors.brandAlt} />
                      </View>
                    </Pressable>
                    {isOpen ? (
                      <View style={[styles.panel, { borderTopColor: colors.border }]}>
                        <Text style={[styles.panelLabel, { color: colors.textSecondary }]} nativeID={`role-${item.id}`}>Role</Text>
                        <View style={styles.roleRow} accessibilityRole="radiogroup" aria-labelledby={`role-${item.id}`}>
                          {ROLES.map((role) => {
                              const checked = item.role === role.id;
                              return (
                                <Pressable
                                  key={role.id}
                                  accessibilityRole="radio"
                                  accessibilityState={{ checked, disabled: isMe }}
                                  aria-checked={checked}
                                  disabled={isMe}
                                  onPress={() => chooseRole(item, role.id)}
                                  style={[
                                      styles.roleChoice,
                                      {
                                          borderColor: checked ? colors.brandAlt : colors.border,
                                          backgroundColor: checked ? `${colors.brandAlt}1A` : colors.surfaceAlt,
                                          borderWidth: checked ? 2 : 1,
                                          opacity: isMe && !checked ? 0.6 : 1,
                                      },
                                  ]}
                                >
                                  {checked ? <Ionicons name="checkmark" size={16} color={colors.brandAlt} /> : null}
                                  <Text style={[styles.roleChoiceText, { color: checked ? colors.brandAlt : colors.textPrimary }]}>{role.label}</Text>
                                </Pressable>
                              );
                          })}
                        </View>
                        {isMe ? (
                          <Text style={[styles.itemSub, { color: colors.textSecondary }]}>
                            You can&apos;t change your own role or delete your own account here.
                          </Text>
                        ) : (
                          <>
                            {item.role === 'trainer' ? (
                              <Text style={[styles.itemSub, { color: colors.textSecondary }]}>
                                A trainer who gets a different role loses access to all their clients.
                              </Text>
                            ) : null}
                            <Pressable
                              accessibilityRole="button"
                              accessibilityLabel={`Delete user ${item.displayName}`}
                              onPress={() => confirmDelete(item)}
                              style={({ pressed }) => [
                                  styles.deleteButton,
                                  { borderColor: colors.danger, opacity: pressed ? 0.8 : 1 },
                              ]}
                            >
                              <Ionicons name="trash-outline" size={18} color={colors.danger} />
                              <Text style={[styles.deleteText, { color: colors.danger }]}>Delete user</Text>
                            </Pressable>
                          </>
                        )}
                      </View>
                    ) : null}
                  </Card>
                );
            }}
          />
        )}
      </View>
    </SafeAreaView>);
}

function StatPill({ icon, label, value, colors, tint }) {
    return (
      <View style={[styles.statPill, { backgroundColor: colors.surface, borderColor: colors.border }]}>
        <Ionicons name={icon} size={15} color={tint} />
        <Text style={[styles.statValue, { color: colors.textPrimary }]}>{value}</Text>
        <Text style={[styles.statLabel, { color: colors.textSecondary }]}>{label}</Text>
      </View>
    );
}

const styles = StyleSheet.create({
    retryButton: { alignSelf: 'stretch', marginTop: 4 },
    safe: { flex: 1 },
    container: { flex: 1, padding: 20, gap: 14 },
    statsRow: { flexDirection: 'row', gap: 8 },
    statPill: {
        flex: 1,
        borderWidth: 1,
        borderRadius: 10,
        paddingVertical: 8,
        alignItems: 'center',
        gap: 2,
    },
    statValue: { fontSize: 16, fontWeight: '900' },
    statLabel: { fontSize: 10, fontWeight: '800' },
    searchBox: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 8,
        borderWidth: 1,
        borderRadius: 10,
        paddingHorizontal: 12,
        height: 44,
    },
    searchInput: { flex: 1, fontSize: 14, fontWeight: '600' },
    list: { gap: 10, paddingBottom: 24 },
    item: { gap: 12 },
    itemRow: { flexDirection: 'row', alignItems: 'center', gap: 10, minHeight: 48 },
    clearButton: { width: 44, height: 44, alignItems: 'center', justifyContent: 'center', marginRight: -10 },
    roleInline: { fontWeight: '800' },
    manage: { flexDirection: 'row', alignItems: 'center', gap: 2 },
    manageText: { fontSize: 13, fontWeight: '800' },
    panel: { borderTopWidth: StyleSheet.hairlineWidth, paddingTop: 12, gap: 10 },
    panelLabel: { fontSize: 13, fontWeight: '700' },
    roleRow: { flexDirection: 'row', gap: 8 },
    roleChoice: {
        flex: 1,
        minHeight: 44,
        borderRadius: 8,
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'center',
        gap: 4,
    },
    roleChoiceText: { fontSize: 14, fontWeight: '800' },
    deleteButton: {
        minHeight: 44,
        borderRadius: 8,
        borderWidth: 1,
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'center',
        gap: 8,
        alignSelf: 'flex-start',
        paddingHorizontal: 16,
    },
    deleteText: { fontSize: 15, fontWeight: '800' },
    itemIcon: {
        width: 44,
        height: 44,
        borderRadius: 8,
        alignItems: 'center',
        justifyContent: 'center',
    },
    itemCopy: { flex: 1, minWidth: 0 },
    itemTitle: { fontWeight: '900', fontSize: 15 },
    itemSub: { fontSize: 12, marginTop: 2 },
    emptyCard: { alignItems: 'center', gap: 10, paddingVertical: 28 },
    empty: { textAlign: 'center', lineHeight: 20 },
});
