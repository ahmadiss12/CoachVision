import { confirmAction, showMessage } from '@/src/services/dialogs';
import { Ionicons } from '@expo/vector-icons';
import { useFocusEffect, useRouter } from 'expo-router';
import React, { useCallback, useRef, useState } from 'react';
import { FlatList, Platform, Pressable, RefreshControl, Share, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Card } from '@/src/components/Card';
import { PrimaryButton } from '@/src/components/PrimaryButton';
import { ScreenHeader } from '@/src/components/ScreenHeader';
import { createInvite, inviteShareMessage, listInvites, revokeInvite } from '@/src/services/api/trainer';
import { formatDate } from '@/src/services/format';
import { alertIfPlanRequired } from '@/src/services/plan-alert';
import { useAppState } from '@/src/state/app-state';
import { getThemeColors } from '@/src/theme/colors';

const MONO = Platform.select({ ios: 'Menlo', android: 'monospace', default: 'ui-monospace, Menlo, Consolas, monospace' });

const STATUS_LABELS = {
    pending: 'Waiting to be used',
    accepted: 'Used',
    revoked: 'Cancelled',
    expired: 'Expired',
};

const STATUS_ICONS = {
    pending: 'hourglass-outline',
    accepted: 'checkmark-circle-outline',
    revoked: 'ban-outline',
    expired: 'time-outline',
};

export function TrainerInvitesScreen() {
    const router = useRouter();
    const { themeMode, ensureFreshAccessToken } = useAppState();
    const colors = getThemeColors(themeMode);
    const [invites, setInvites] = useState([]);
    const [isLoading, setIsLoading] = useState(true);
    const latestRequest = useRef(0);
    const [loadError, setLoadError] = useState(null);
    const [isCreating, setIsCreating] = useState(false);

    const statusColors = {
        pending: colors.warning ?? colors.brandAlt,
        accepted: colors.success,
        revoked: colors.danger,
        expired: colors.textSecondary,
    };

    const refresh = useCallback(async () => {
        const request = ++latestRequest.current;
        setIsLoading(true);
        setLoadError(null);
        try {
            const rows = await listInvites().catch(async (error) => {
                if (error?.status !== 401 || !(await ensureFreshAccessToken())) throw error;
                return listInvites();
            });
            if (request === latestRequest.current) setInvites(rows);
        } catch (error) {
            if (request === latestRequest.current) setLoadError(error?.message || 'Could not load invites.');
        } finally {
            if (request === latestRequest.current) setIsLoading(false);
        }
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    // Tabs stay mounted, so reload whenever the tab is shown again.
    useFocusEffect(
        useCallback(() => {
            refresh();
        }, [refresh]),
    );

    const shareCode = async (token) => {
        try {
            await Share.share({
                message: inviteShareMessage(token),
            });
        } catch (error) {
            if (error?.name === 'AbortError') return;
            if (Platform.OS === 'web') {
                window.prompt('Copy this invite code and send it to your client.', token);
            } else {
                showMessage('Could not share invite', 'Press and hold the code to copy it.');
            }
        }
    };

    const handleCreate = async () => {
        setIsCreating(true);
        try {
            const invite = await createInvite({});
            await refresh();
            if (Platform.OS !== 'web') shareCode(invite.token);
        } catch (err) {
            if (alertIfPlanRequired(err, router)) {
                return;
            }
            showMessage('Failed', err?.message || 'Could not create an invite.');
        } finally {
            setIsCreating(false);
        }
    };

    const handleRevoke = (invite) => {
        confirmAction('Revoke invite', `Code ${invite.token} will stop working immediately.`, 'Revoke', async () => {
            try {
                await revokeInvite(invite.id);
                setInvites((rows) => rows.filter((row) => row.id !== invite.id));
                await refresh();
            } catch (error) {
                showMessage('Could not revoke invite', error?.message || 'Try again.');
            }
        });
    };

    return (<SafeAreaView edges={['top', 'left', 'right']} role="main" style={[styles.safe, { backgroundColor: colors.background }]}>
      <View style={styles.container}>
        <ScreenHeader
          icon="mail-open-outline"
          title="Client invites"
          subtitle="Share a code to onboard a client."
        />
        <PrimaryButton
          icon="add-circle-outline"
          title={isCreating ? 'Creating…' : 'New invite code'}
          onPress={handleCreate}
          disabled={isCreating}
        />
        {loadError ? (
          <Card style={styles.emptyCard}>
            <Text accessibilityRole="alert" style={[styles.empty, { color: colors.danger }]}>{loadError}</Text>
            <PrimaryButton title="Try again" icon="refresh-outline" variant="secondary" onPress={refresh}/>
          </Card>
        ) : null}
        {invites.length === 0 && !isLoading && !loadError ? (
          <Card style={styles.emptyCard}>
            <View style={[styles.emptyIcon, { backgroundColor: colors.surfaceAlt }]}>
              <Ionicons name="mail-outline" size={28} color={colors.textSecondary} />
            </View>
            <Text style={[styles.emptyTitle, { color: colors.textPrimary }]}>No invites yet</Text>
            <Text style={[styles.empty, { color: colors.textSecondary }]}>
              Create a code and send it to your client — codes work once and expire after 7 days.
            </Text>
          </Card>
        ) : (
          <FlatList
            data={invites}
            keyExtractor={(item) => item.id}
            refreshControl={<RefreshControl refreshing={isLoading} onRefresh={refresh} tintColor={colors.brandAlt} />}
            contentContainerStyle={styles.list}
            showsVerticalScrollIndicator={false}
            renderItem={({ item }) => (
              <Card style={styles.item}>
                <View style={styles.itemTop}>
                  <View style={[styles.itemIcon, { backgroundColor: `${statusColors[item.status]}22` }]}>
                    <Ionicons name={STATUS_ICONS[item.status] ?? 'mail-outline'} size={20} color={statusColors[item.status]} />
                  </View>
                  <View style={styles.itemCopy}>
                    <Text
                      style={[styles.code, { color: colors.textPrimary }]}
                      selectable
                      accessibilityLabel={`Invite code ${item.token.split('').join(' ')}`}
                    >
                      {item.token}
                    </Text>
                    <Text style={[styles.itemSub, { color: statusColors[item.status] }]}>
                      {STATUS_LABELS[item.status] ?? item.status}
                      {item.status === 'pending' ? ` · Expires ${formatDate(item.expiresAt)}` : ''}
                    </Text>
                    {item.email ? (
                      <Text style={[styles.itemSub, { color: colors.textSecondary }]}>For {item.email}</Text>
                    ) : null}
                  </View>
                </View>
                {item.status === 'pending' ? (
                  <View style={styles.actions}>
                    <CardAction
                      icon="share-social-outline"
                      title="Share"
                      color={colors.brandAlt}
                      colors={colors}
                      onPress={() => shareCode(item.token)}
                    />
                    <CardAction
                      icon="close-circle-outline"
                      title="Revoke"
                      color={colors.danger}
                      colors={colors}
                      onPress={() => handleRevoke(item)}
                    />
                  </View>
                ) : null}
              </Card>
            )}
          />
        )}
      </View>
    </SafeAreaView>);
}

function CardAction({ icon, title, color, colors, onPress }) {
    return (
      <Pressable
        accessibilityRole="button"
        onPress={onPress}
        style={({ pressed }) => [
            styles.actionButton,
            { borderColor: color, backgroundColor: colors.surface, opacity: pressed ? 0.8 : 1 },
        ]}
      >
        <Ionicons name={icon} size={18} color={color} />
        <Text style={[styles.actionText, { color: colors.textPrimary }]}>{title}</Text>
      </Pressable>
    );
}

const styles = StyleSheet.create({
    safe: { flex: 1 },
    container: { flex: 1, padding: 20, gap: 14 },
    list: { gap: 10, paddingBottom: 24 },
    item: { gap: 12 },
    itemTop: { flexDirection: 'row', alignItems: 'center', gap: 12 },
    actions: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', gap: 12 },
    actionButton: {
        minHeight: 44,
        minWidth: 112,
        paddingHorizontal: 16,
        borderRadius: 8,
        borderWidth: 1,
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'center',
        gap: 8,
    },
    actionText: { fontSize: 15, fontWeight: '800' },
    itemIcon: {
        width: 44,
        height: 44,
        borderRadius: 8,
        alignItems: 'center',
        justifyContent: 'center',
    },
    itemCopy: { flex: 1, minWidth: 0 },
    code: { fontFamily: MONO, fontWeight: '700', fontSize: 20, letterSpacing: 1.5 },
    itemSub: { fontSize: 13, fontWeight: '700', marginTop: 2 },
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
