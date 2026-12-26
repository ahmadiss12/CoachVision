import { Ionicons } from '@expo/vector-icons';
import { useFocusEffect, useRouter } from 'expo-router';
import React, { useCallback, useState } from 'react';
import { Platform, Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Card } from '@/src/components/Card';
import { Input } from '@/src/components/Input';
import { PrimaryButton } from '@/src/components/PrimaryButton';
import { ScreenHeader } from '@/src/components/ScreenHeader';
import { confirmAction, showMessage } from '@/src/services/dialogs';
import { listBlocks, setBlocked } from '@/src/services/api/chat';
import { unlinkTrainer, acceptInvite, formatInviteCodeInput, listMyTrainers } from '@/src/services/api/trainer';
import { formatDate } from '@/src/services/format';
import { useAppState } from '@/src/state/app-state';
import { getThemeColors } from '@/src/theme/colors';

export function MyCoachScreen() {
    const router = useRouter();
    const { themeMode, ensureFreshAccessToken } = useAppState();
    const colors = getThemeColors(themeMode);
    const [trainers, setTrainers] = useState([]);
    const [isLoaded, setIsLoaded] = useState(false);
    const [code, setCode] = useState('');
    const [codeError, setCodeError] = useState(null);
    const [joinedMessage, setJoinedMessage] = useState(null);
    const [isJoining, setIsJoining] = useState(false);
    const [showJoinAnother, setShowJoinAnother] = useState(false);

    const [consent, setConsent] = useState(false);
    const [blocks, setBlocks] = useState([]);
    const [loadError, setLoadError] = useState(false);

    const refresh = useCallback(async () => {
        setLoadError(false);
        async function load(call, save) {
            try {
                save(await call());
            } catch (err) {
                if (err?.status !== 401 || !(await ensureFreshAccessToken())) throw err;
                save(await call());
            }
        }
        const results = await Promise.allSettled([load(listMyTrainers, setTrainers), load(listBlocks, setBlocks)]);
        setLoadError(results.some((result) => result.status === 'rejected'));
        setIsLoaded(true);
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    useFocusEffect(useCallback(() => {
        refresh();
    }, [refresh]));

    const disconnect = (trainer) => confirmAction(
        `Disconnect from ${trainer.displayName}?`,
        'This coach will lose access to your workouts, live metrics and chat. Your workout history stays in your account.',
        'Disconnect',
        async () => {
            try {
                await unlinkTrainer(trainer.clientId);
                setTrainers((rows) => rows.filter((row) => row.clientId !== trainer.clientId));
                setJoinedMessage('Coach disconnected.');
                setConsent(false);
            } catch (err) {
                showMessage('Could not disconnect', err.message);
            }
        },
    );

    const unblock = (person) => confirmAction(
        `Unblock ${person.partnerName}?`, 'A new invite is required to reconnect.', 'Unblock',
        async () => {
            try {
                await setBlocked(person.partnerId, false);
                setBlocks((rows) => rows.filter((row) => row.partnerId !== person.partnerId));
            } catch (err) {
                showMessage('Could not unblock', err.message);
            }
        },
    );

    const changeCode = (text) => {
        setConsent(false);
        setCode(formatInviteCodeInput(text));
        setCodeError(null);
        setJoinedMessage(null);
    };

    const handleJoin = async () => {
        if (!consent || isJoining) return;
        const token = code.trim();
        if (!token) {
            setCodeError('Enter the code your coach sent you.');
            return;
        }
        setIsJoining(true);
        setCodeError(null);
        try {
            const result = await acceptInvite(token, consent);
            setCode('');
            setConsent(false);
            setShowJoinAnother(false);
            setJoinedMessage(`${result.trainerName} is now your coach.`);
            await refresh();
        } catch (err) {
            setCodeError(err?.message || "That code didn't work. Check it with your coach and try again.");
        } finally {
            setIsJoining(false);
        }
    };

    const openChat = (trainer) =>
        router.push({
            pathname: '/(app)/chat',
            params: { partnerId: trainer.clientId, partnerName: trainer.displayName },
        });

    const isLinked = trainers.length > 0;

    const joinForm = (
      <View style={styles.joinForm}>
        <Input
          icon="key-outline"
          label="Invite code"
          editable={!isJoining}
          value={code}
          placeholder="e.g. K7QF-4MZ2"
          autoCapitalize="characters"
          autoCorrect={false}
          autoComplete="off"
          onChangeText={changeCode}
          onSubmitEditing={handleJoin}
          returnKeyType="go"
          error={codeError}
          hint="Letters and numbers from your coach. Capitals and the dash are added for you."
          style={[styles.codeInput, { color: colors.textPrimary }]}
        />
        <Pressable
          accessibilityRole="checkbox"
          accessibilityState={{ checked: consent }}
          style={styles.disclosure}
          disabled={isJoining}
          onPress={() => setConsent(!consent)}
        >
          <Ionicons name={consent ? 'checkbox' : 'square-outline'} size={24} color={colors.brandAlt} />
          <Text style={[styles.itemCopy, { color: colors.textPrimary }]}>
            I agree to share my name, email, past and future workouts (including any recorded body weight), form scores and live workout metrics with the coach who issued this code. We can message each other. I can disconnect here at any time.
          </Text>
        </Pressable>
        <PrimaryButton
          icon="link-outline"
          title={isJoining ? 'Connecting…' : 'Connect with coach'}
          onPress={handleJoin}
          disabled={isJoining || !consent}
        />
      </View>
    );

    return (<SafeAreaView role="main" style={[styles.safe, { backgroundColor: colors.background }]}>
      <ScrollView automaticallyAdjustKeyboardInsets contentContainerStyle={styles.container} keyboardShouldPersistTaps="handled">
        <ScreenHeader
          showBack
          icon="clipboard-outline"
          title="My coach"
          subtitle={isLinked ? 'Your coach sees your workouts and can message you.' : 'Connect with a trainer to get guided workouts.'}
        />

        {joinedMessage ? (
          <View accessibilityLiveRegion="polite" aria-live="polite" style={[styles.notice, { borderColor: colors.success, backgroundColor: `${colors.success}1A` }]}>
            <Ionicons name="checkmark-circle-outline" size={20} color={colors.success} />
            <Text style={[styles.noticeText, { color: colors.textPrimary }]}>{joinedMessage}</Text>
          </View>
        ) : null}

        {loadError && <PrimaryButton title="Could not load all connections. Retry" variant="secondary" onPress={refresh} />}
        {!isLoaded ? null : isLinked ? (
          <>
            {trainers.map((trainer) => (
              <Card key={trainer.clientId} style={styles.trainerCard}>
                <View style={styles.trainerItem}>
                  <View style={[styles.itemIcon, { backgroundColor: `${colors.success}22` }]}>
                    <Ionicons name="person-outline" size={20} color={colors.success} />
                  </View>
                  <View style={styles.itemCopy}>
                    <Text style={[styles.itemTitle, { color: colors.textPrimary }]}>{trainer.displayName}</Text>
                    <Text style={[styles.itemSub, { color: colors.textSecondary }]}>{trainer.email}</Text>
                    <Text style={[styles.itemSub, { color: colors.textSecondary }]}>
                      Coaching you since {formatDate(trainer.linkedAt)}
                    </Text>
                  </View>
                </View>
                <PrimaryButton
                  icon="chatbubbles-outline"
                  title="Message"
                  variant="secondary"
                  accessibilityRole="button"
                  accessibilityLabel={`Message ${trainer.displayName}`}
                  onPress={() => openChat(trainer)}
                />
                <PrimaryButton title="Disconnect coach" variant="ghost" onPress={() => disconnect(trainer)} />
              </Card>
            ))}

            <Card style={styles.joinCard}>
              <Pressable
                accessibilityRole="button"
                accessibilityState={{ expanded: showJoinAnother }}
                aria-expanded={showJoinAnother}
                onPress={() => { setConsent(false); setShowJoinAnother((open) => !open); }}
                style={styles.disclosure}
              >
                <View style={styles.itemCopy}>
                  <Text style={[styles.sectionTitle, { color: colors.textPrimary }]}>Join another coach</Text>
                  <Text style={[styles.itemSub, { color: colors.textSecondary }]}>Got a code from a different coach?</Text>
                </View>
                <Ionicons name={showJoinAnother ? 'chevron-up' : 'chevron-down'} size={20} color={colors.brandAlt} />
              </Pressable>
              {showJoinAnother ? joinForm : null}
            </Card>
          </>
        ) : (
          <Card style={styles.joinCard}>
            <Text style={[styles.sectionTitle, { color: colors.textPrimary }]}>{"Enter your coach's code"}</Text>
            <Text style={[styles.itemSub, { color: colors.textSecondary }]}>
              Your coach can make one in their Invites tab and share it with you.
            </Text>
            {joinForm}
          </Card>
        )}
        {blocks.length > 0 && (
          <Card style={styles.joinCard}>
            <Text style={[styles.sectionTitle, { color: colors.textPrimary }]}>Blocked users</Text>
            {blocks.map((person) => (
              <PrimaryButton key={person.partnerId} title={`Unblock ${person.partnerName}`} variant="secondary" onPress={() => unblock(person)} />
            ))}
          </Card>
        )}
      </ScrollView>
    </SafeAreaView>);
}

const styles = StyleSheet.create({
    safe: { flex: 1 },
    container: { padding: 20, gap: 14, paddingBottom: 40 },
    joinCard: { gap: 14 },
    joinForm: { gap: 14 },
    trainerCard: { gap: 14 },
    disclosure: { minHeight: 44, flexDirection: 'row', alignItems: 'center', gap: 12 },
    codeInput: {
        flex: 1,
        minWidth: 0,
        paddingVertical: 12,
        fontSize: 18,
        letterSpacing: 1.5,
        fontFamily: Platform.select({ ios: 'Menlo', android: 'monospace', default: 'ui-monospace, Menlo, Consolas, monospace' }),
    },
    notice: { flexDirection: 'row', alignItems: 'center', gap: 10, borderWidth: 1, borderRadius: 8, padding: 12 },
    noticeText: { flex: 1, fontSize: 15, fontWeight: '700' },
    sectionTitle: { fontSize: 17, fontWeight: '900' },
    trainerItem: { flexDirection: 'row', alignItems: 'center', gap: 12 },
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
});
