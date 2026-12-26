import { Ionicons } from '@expo/vector-icons';
import { useLocalSearchParams } from 'expo-router';
import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  FlatList,
  KeyboardAvoidingView,
  Platform,
  Pressable,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { PrimaryButton } from '@/src/components/PrimaryButton';
import { confirmAction, showMessage } from '@/src/services/dialogs';
import { ScreenHeader } from '@/src/components/ScreenHeader';
import { openChatSocket, getMessages, reportMessage, sendMessage, setBlocked } from '@/src/services/api/chat';
import { formatDate, formatTime, toDate } from '@/src/services/format';
import { useAppState } from '@/src/state/app-state';
import { getThemeColors } from '@/src/theme/colors';

function dayKey(value) {
    const date = toDate(value);
    return date ? `${date.getFullYear()}-${date.getMonth()}-${date.getDate()}` : 'unknown';
}

function dayLabel(value, now = new Date()) {
    const date = toDate(value);
    if (!date) {
        return '';
    }
    const startOf = (d) => new Date(d.getFullYear(), d.getMonth(), d.getDate());
    const diff = Math.round((startOf(now) - startOf(date)) / 86400000);
    return diff === 0 ? 'Today' : diff === 1 ? 'Yesterday' : formatDate(date, now);
}

/** Oldest-first messages with a day separator before each new day, newest first for the inverted list. */
function withDaySeparators(messages) {
    const rows = [];
    let lastDay = null;
    for (const message of messages) {
        const key = dayKey(message.createdAt);
        if (key !== lastDay) {
            rows.push({ type: 'day', id: `day-${key}`, label: dayLabel(message.createdAt) });
            lastDay = key;
        }
        rows.push({ type: 'message', ...message });
    }
    return rows.reverse();
}

export function ChatScreen() {
    const { partnerId, partnerName } = useLocalSearchParams();
    const { authUser, authTokens, ensureFreshAccessToken, themeMode } = useAppState();
    const colors = getThemeColors(themeMode);
    const [messages, setMessages] = useState([]);
    const [draft, setDraft] = useState('');
    const [isSending, setIsSending] = useState(false);
    const [report, setReport] = useState(null);
    const [reason, setReason] = useState('');
    const [busy, setBusy] = useState(false);
    const [blocked, setIsBlocked] = useState(false);
    const [unavailable, setUnavailable] = useState(false);

    const toggleBlock = () => confirmAction(
        `${blocked ? 'Unblock' : 'Block'} ${partnerName || 'this user'}?`,
        blocked ? 'A new invite is required to reconnect.' :
            'This ends coaching and stops messages and new links. You can still report received messages here until you leave.',
        blocked ? 'Unblock' : 'Block',
        async () => {
            setBusy(true);
            try {
                await setBlocked(partnerId, !blocked);
                setIsBlocked(!blocked);
                setUnavailable(true);
                setDraft('');
            } catch (err) {
                showMessage('Could not update block', err.message);
            } finally {
                setBusy(false);
            }
        },
    );

    const submitReport = async () => {
        if (!report || !reason.trim() || busy) return;
        setBusy(true);
        try {
            await reportMessage(partnerId, report.id, reason.trim());
            setReport(null);
            setReason('');
            showMessage('Report sent', 'A moderator can now review this message.');
        } catch (err) {
            showMessage('Could not report message', err.message);
        } finally {
            setBusy(false);
        }
    };

    const socketRef = useRef(null);

    const load = useCallback(async () => {
        if (!partnerId || unavailable) return;
        try {
            setMessages(await getMessages(partnerId));
        } catch (err) {
            if (err?.status === 404 || err?.status === 403) setUnavailable(true);
            if (err?.status === 401 && (await ensureFreshAccessToken())) {
                try {
                    setMessages(await getMessages(partnerId));
                } catch {
                    // empty thread shown
                }
            }
        }
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [partnerId, unavailable]);

    useEffect(() => {
        load();
    }, [load]);

    // Live delivery over WebSocket, with a slow poll as a safety net.
    useEffect(() => {
        if (unavailable || !partnerId || !authTokens?.accessToken) return undefined;
        let socket;
        try {
            socket = openChatSocket(authTokens.accessToken);
            socketRef.current = socket;
            socket.onmessage = (event) => {
                try {
                    const message = JSON.parse(event.data);
                    if (
                        message.type === 'message' &&
                        (message.senderId === partnerId || message.recipientId === partnerId)
                    ) {
                        setMessages((prev) =>
                            prev.some((m) => m.id === message.id) ? prev : [...prev, message],
                        );
                    }
                } catch {
                    // ignore malformed frames
                }
            };
        } catch {
            socket = null;
        }
        const poll = setInterval(load, 15000);
        return () => {
            clearInterval(poll);
            if (socket) socket.close();
        };
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [partnerId, authTokens?.accessToken, unavailable]);

    const submit = async () => {
        const body = draft.trim();
        if (!body || isSending || busy || unavailable) return;
        setIsSending(true);
        try {
            const sent = await sendMessage(partnerId, body);
            setDraft('');
            setMessages((prev) => (prev.some((m) => m.id === sent.id) ? prev : [...prev, sent]));
        } catch (err) {
            showMessage('Message not sent', err.message);
        } finally {
            setIsSending(false);
        }
    };

    const myId = authUser?.id;
    const onBrandAlt = colors.onBrandAlt ?? '#04222B';
    const canSend = Boolean(draft.trim()) && !isSending && !busy;

    return (<SafeAreaView role="main" style={[styles.safe, { backgroundColor: colors.background }]} edges={['top', 'left', 'right']}>
      <KeyboardAvoidingView
        style={styles.flex}
        behavior={Platform.OS === 'ios' ? 'padding' : undefined}
        keyboardVerticalOffset={0}
      >
        <View style={styles.container}>
          <ScreenHeader
            showBack
            icon="chatbubbles-outline"
            title={partnerName || 'Chat'}
            subtitle={blocked ? 'User blocked. Coaching has ended.' : unavailable ? 'This chat is unavailable.' : 'Reported messages are shared with moderators.'}
          />
          {(!unavailable || blocked) && !report && (
            <PrimaryButton title={blocked ? 'Unblock user' : 'Block user'} variant="ghost" disabled={busy || isSending} onPress={toggleBlock} />
          )}
          <FlatList
            data={withDaySeparators(messages)}
            inverted
            keyExtractor={(item) => item.id}
            contentContainerStyle={styles.list}
            showsVerticalScrollIndicator={false}
            renderItem={({ item }) => {
                if (item.type === 'day') {
                    return (
                      <View style={styles.dayRow} accessibilityRole="header">
                        <Text style={[styles.dayText, { color: colors.textSecondary, backgroundColor: colors.surfaceAlt }]}>{item.label}</Text>
                      </View>
                    );
                }
                const mine = item.senderId === myId;
                return (
                  <View style={[styles.bubbleRow, mine ? styles.mineRow : styles.theirsRow]}>
                    <View
                      style={[
                        styles.bubble,
                        mine
                          ? { backgroundColor: colors.brandAlt }
                          : { backgroundColor: colors.surface, borderColor: colors.border, borderWidth: 1 },
                      ]}
                    >
                      <Text style={[styles.bubbleText, { color: mine ? onBrandAlt : colors.textPrimary }]}>
                        {item.body}
                      </Text>
                      <Text style={[styles.bubbleTime, { color: mine ? onBrandAlt : colors.textSecondary }]}>
                        {formatTime(item.createdAt)}
                      </Text>
                      {item.senderId === partnerId && (
                        <Pressable
                          accessibilityRole="button"
                          accessibilityLabel={`Report message: ${item.body}`}
                          disabled={busy || !!report || isSending}
                          style={{ minHeight: 44, justifyContent: 'center' }}
                          onPress={() => setReport(item)}
                        >
                          <Text style={{ color: colors.brandAlt }}>Report</Text>
                        </Pressable>
                      )}
                    </View>
                  </View>
                );
            }}
            ListEmptyComponent={
              <Text style={[styles.empty, { color: colors.textSecondary }]}>
                {unavailable ? 'Messaging is unavailable.' : 'Say hello — this is the start of your conversation.'}
              </Text>
            }
          />
          {report ? (
            <View style={{ gap: 8 }}>
              <Text numberOfLines={2} style={{ color: colors.textPrimary }}>Report to moderators — {report.body}</Text>
              <TextInput
                autoFocus accessibilityLabel="Reason for reporting" placeholder="Why are you reporting this message?"
                placeholderTextColor={colors.textSecondary} style={{ color: colors.textPrimary, padding: 12 }}
                value={reason} onChangeText={setReason} maxLength={500} editable={!busy}
              />
              <PrimaryButton title="Send report" disabled={!reason.trim()} busy={busy} onPress={submitReport} />
              <PrimaryButton title="Cancel" variant="ghost" disabled={busy} onPress={() => { setReport(null); setReason(''); }} />
            </View>
          ) : !unavailable && (
            <View style={[styles.inputRow, { backgroundColor: colors.surface, borderColor: colors.border }]}>
              <TextInput
                style={[styles.input, { color: colors.textPrimary }]}
                value={draft}
                onChangeText={setDraft}
                placeholder="Write a message…"
                placeholderTextColor={colors.textSecondary}
                multiline
                maxLength={2000}
                accessibilityLabel={`Message to ${partnerName || 'your chat partner'}`}
              />
              <Pressable
                onPress={submit}
                disabled={!canSend}
                accessibilityRole="button"
                accessibilityLabel="Send message"
                accessibilityState={{ disabled: !canSend }}
                style={[
                  styles.sendButton,
                  { backgroundColor: canSend ? colors.brandAlt : colors.surfaceAlt },
                ]}
              >
                <Ionicons name="send" size={20} color={canSend ? onBrandAlt : colors.textSecondary} />
              </Pressable>
            </View>
          )}
        </View>
      </KeyboardAvoidingView>
    </SafeAreaView>);
}

const styles = StyleSheet.create({
    safe: { flex: 1 },
    flex: { flex: 1 },
    container: { flex: 1, padding: 20, gap: 10 },
    list: { gap: 8, paddingVertical: 8 },
    bubbleRow: { flexDirection: 'row' },
    mineRow: { justifyContent: 'flex-end' },
    theirsRow: { justifyContent: 'flex-start' },
    bubble: {
        maxWidth: '80%',
        borderRadius: 14,
        paddingHorizontal: 13,
        paddingVertical: 9,
        gap: 3,
    },
    bubbleText: { fontSize: 15, lineHeight: 20, fontWeight: '600' },
    bubbleTime: { fontSize: 11, fontWeight: '700', alignSelf: 'flex-end' },
    empty: { textAlign: 'center', transform: [{ scaleY: -1 }], paddingVertical: 30 },
    inputRow: {
        flexDirection: 'row',
        alignItems: 'flex-end',
        gap: 8,
        borderWidth: 1,
        borderRadius: 14,
        paddingHorizontal: 12,
        paddingVertical: 8,
    },
    input: { flex: 1, fontSize: 15, maxHeight: 110, minHeight: 44, paddingTop: 10 },
    dayRow: { alignItems: 'center', paddingVertical: 6 },
    dayText: { fontSize: 12, fontWeight: '800', paddingHorizontal: 10, paddingVertical: 3, borderRadius: 10, overflow: 'hidden' },
    sendButton: {
        width: 44,
        height: 44,
        borderRadius: 22,
        alignItems: 'center',
        justifyContent: 'center',
    },
});
