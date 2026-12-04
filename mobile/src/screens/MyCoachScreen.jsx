import { Ionicons } from '@expo/vector-icons';
import { useRouter } from 'expo-router';
import React, { useCallback, useEffect, useState } from 'react';
import { Platform, Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Card } from '@/src/components/Card';
import { Input } from '@/src/components/Input';
import { PrimaryButton } from '@/src/components/PrimaryButton';
import { ScreenHeader } from '@/src/components/ScreenHeader';
import { acceptInvite, formatInviteCodeInput, listMyTrainers } from '@/src/services/api/trainer';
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

    const refresh = useCallback(async () => {
        try {
            setTrainers(await listMyTrainers());
        } catch (err) {
            if (err?.status === 401 && (await ensureFreshAccessToken())) {
                try {
                    setTrainers(await listMyTrainers());
                } catch {
                    // shown via empty state
                }
            }
        } finally {
            setIsLoaded(true);
        }
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    useEffect(() => {
        refresh();
    }, [refresh]);

    const changeCode = (text) => {
        setCode(formatInviteCodeInput(text));
        setCodeError(null);
        setJoinedMessage(null);
    };

    const handleJoin = async () => {
        const token = code.trim();
        if (!token) {
            setCodeError('Enter the code your coach sent you.');
            return;
        }
        setIsJoining(true);
        setCodeError(null);
        try {
            const result = await acceptInvite(token);
            setCode('');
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
        <PrimaryButton
          icon="link-outline"
          title={isJoining ? 'Connecting…' : 'Connect with coach'}
          onPress={handleJoin}
          disabled={isJoining}
        />
      </View>
    );

    return (<SafeAreaView role="main" style={[styles.safe, { backgroundColor: colors.background }]}>
      <ScrollView contentContainerStyle={styles.container} keyboardShouldPersistTaps="handled">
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
              </Card>
            ))}

            <Card style={styles.joinCard}>
              <Pressable
                accessibilityRole="button"
                accessibilityState={{ expanded: showJoinAnother }}
                aria-expanded={showJoinAnother}
                onPress={() => setShowJoinAnother((open) => !open)}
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
