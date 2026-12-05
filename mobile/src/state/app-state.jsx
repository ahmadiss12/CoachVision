import React, {
    createContext,
    useContext,
    useEffect,
    useMemo,
    useRef,
    useState,
    useSyncExternalStore,
} from 'react';
import { AppState } from 'react-native';
import { getExerciseMetadata } from '../constants/exercise-metadata';
import {
  changePassword as requestPasswordChange,
  loginUser,
  logoutUser,
  refreshAuthToken,
  registerUser,
} from '../services/api/auth';
import { getEntitlements } from '../services/api/billing';
import { clearApiAuthTokens, NETWORK_ERROR_MESSAGE, setApiAuthTokens } from '../services/api/client';
import { listExercises } from '../services/api/exercises';
import {
  listFatigueHistory,
  predictFatigue as requestFatiguePrediction,
} from '../services/api/fatigue';
import {
  createSession,
  endSession,
  getSessionFeedback,
  getSessionStats,
  listSessions,
  startSession,
} from '../services/api/sessions';
import {
  createBodyMetricEntry as requestCreateBodyMetricEntry,
  deleteCurrentUser,
  getCurrentUser,
  listBodyMetricEntries,
  updateCurrentUser,
} from '../services/api/users';
import {
  clearStoredAuthTokens,
  loadStoredAuthTokens,
  loadStoredGoals,
  loadStoredThemeMode,
  loadStoredWorkoutPreferences,
  saveStoredAuthTokens,
  saveStoredGoals,
  saveStoredThemeMode,
  saveStoredWorkoutPreferences,
  userStorageKey,
} from '../services/local/app-storage';
import { normalizeEntitlements, UNRESTRICTED_ENTITLEMENTS } from '../services/plan-access';
const defaultMetrics = {
    count: 0,
    state: 'idle',
    angle: 180,
    feedback: 'Stand back so your whole body is in view, then press Play.',
    progress: 0,
    formName: 'Correct',
    formConfidence: null,
    formSource: null,
    confidence: 0,
};
const defaultWorkoutPreferences = {
    difficulty: 'beginner',
};
function computeAgeFromDob(dateOfBirth) {
    if (!dateOfBirth)
        return 18;
    const dob = new Date(dateOfBirth);
    if (Number.isNaN(dob.getTime()))
        return 18;
    const today = new Date();
    let age = today.getFullYear() - dob.getFullYear();
    const monthDiff = today.getMonth() - dob.getMonth();
    const hasBirthdayPassed = monthDiff > 0 || (monthDiff === 0 && today.getDate() >= dob.getDate());
    if (!hasBirthdayPassed)
        age -= 1;
    return Math.max(1, age);
}
const AppStateContext = createContext(null);
// Live metrics arrive ~15x/second. Routing them through AppStateContext would
// re-render every screen mounted under the provider on every frame, so they
// live in their own external store that only the live workout screen reads.
const LiveMetricsContext = createContext(null);
function formatExerciseName(exerciseId) {
    const meta = getExerciseMetadata(exerciseId);
    if (meta.label) {
        return meta.label;
    }
    return String(exerciseId || 'Workout')
        .split(/[_-]+/)
        .filter(Boolean)
        .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
        .join(' ');
}

function summaryFromSession(session) {
    const meta = getExerciseMetadata(session.exerciseId);
    const endedAt = session.endedAt || session.createdAt || new Date().toISOString();
    const startedAt = session.startedAt || session.createdAt || endedAt;
    const startedMs = new Date(startedAt).getTime();
    const endedMs = new Date(endedAt).getTime();
    const fallbackDuration = Number.isFinite(startedMs) && Number.isFinite(endedMs)
        ? Math.max(1, Math.round((endedMs - startedMs) / 1000))
        : 0;
    return {
        id: session.id,
        sessionId: session.id,
        exerciseId: session.exerciseId,
        measurementType: meta.measurementType,
        metricLabel: meta.metricLabel,
        startedAt,
        endedAt,
        durationSec: session.durationSeconds ?? fallbackDuration,
        exerciseName: formatExerciseName(session.exerciseId),
        difficulty: session.difficulty,
        targetSets: session.targetSets ?? 1,
        targetReps: session.targetReps ?? 1,
        externalLoadKg: session.externalLoadKg ?? 0,
        bodyWeightKg: session.bodyWeightKg ?? null,
        reps: session.totalReps ?? 0,
        score: session.avgFormScore ?? 0,
        notes: '',
        feedback: null,
        fatiguePrediction: null,
    };
}

function normalizeBodyMetricEntry(item) {
    return {
        id: String(item.id ?? `${item.date ?? item.entry_date}-${Date.now()}`),
        date: item.date ?? item.entry_date ?? new Date().toISOString().slice(0, 10),
        weightKg: Number(item.weightKg ?? item.weight_kg ?? 0),
        bodyFatPercent: Number(item.bodyFatPercent ?? item.body_fat_percent ?? 0),
    };
}

// Goals saved on the account (null when the person has not set any yet).
function goalsFromUser(user) {
    const weekly = Number(user?.weekly_workout_target);
    if (!Number.isFinite(weekly) || weekly <= 0) {
        return null;
    }
    const targetWeight = Number(user.target_weight_kg);
    const targetBodyFat = Number(user.target_body_fat_percent);
    // The app always saves all three together; anything partial is treated as not set.
    if (!(targetWeight > 0) || !(targetBodyFat > 0)) {
        return null;
    }
    return { targetWeightKg: targetWeight, targetBodyFatPercent: targetBodyFat, weeklyWorkoutTarget: weekly };
}

function emailPrefix(user) {
    return String(user?.email ?? '').split('@')[0] || '';
}

/** The name as the person typed it; the email prefix only if there is no name. */
export function getDisplayName(user, fallback = 'Athlete') {
    const name = String(user?.display_name ?? '').trim();
    return name || emailPrefix(user) || fallback;
}

/** First word of the name, for greetings ("Hi Lina"). */
export function getFirstName(user, fallback = 'there') {
    const name = String(user?.display_name ?? '').trim();
    if (name) {
        return name.split(/\s+/)[0];
    }
    return emailPrefix(user) || fallback;
}

function deviceTimeZone() {
    try {
        return Intl.DateTimeFormat().resolvedOptions().timeZone || null;
    } catch {
        return null;
    }
}

export function AppStateProvider({ children }) {
    const [authUser, setAuthUser] = useState(null);
    const [authTokens, setAuthTokens] = useState(null);
    const [profile, setProfile] = useState(null);
    const [goals, setGoals] = useState(null);
    const [themeMode, setThemeMode] = useState('dark');
    const [workoutPreferences, setWorkoutPreferences] = useState(defaultWorkoutPreferences);
    const [isHydrating, setIsHydrating] = useState(true);
    // Set when start-up couldn't reach the server; the person stays signed in.
    const [startupError, setStartupError] = useState(null);
    const [startupAttempt, setStartupAttempt] = useState(0);
    const [isBusy, setIsBusy] = useState(false);
    const [latestError, setLatestError] = useState(null);
    const [currentSession, setCurrentSession] = useState(null);
    const [latestSummary, setLatestSummary] = useState(null);
    const [latestFeedback, setLatestFeedback] = useState(null);
    const [latestFatiguePrediction, setLatestFatiguePrediction] = useState(null);
    const [fatigueHistory, setFatigueHistory] = useState([]);
    const [availableExercises, setAvailableExercises] = useState([]);
    const [history, setHistory] = useState([]);
    // Real totals from the server. `history` only holds the sessions inside the
    // plan's history window, so counting it would undercount on the free plan.
    const [sessionStats, setSessionStats] = useState(null);
    const [bodyMetrics, setBodyMetrics] = useState([]);
    const [entitlements, setEntitlements] = useState(UNRESTRICTED_ENTITLEMENTS);
    const userKeyRef = useRef(null);
    const liveMetricsRef = useRef(defaultMetrics);
    const liveMetricsListenersRef = useRef(new Set());

    // Stable store identity, so subscribing never tears down on re-render.
    const liveMetricsStore = useMemo(() => ({
        subscribe: (listener) => {
            liveMetricsListenersRef.current.add(listener);
            return () => {
                liveMetricsListenersRef.current.delete(listener);
            };
        },
        getSnapshot: () => liveMetricsRef.current,
    }), []);

    const setTokensEverywhere = (tokens) => {
        setAuthTokens(tokens);
        if (tokens) {
            setApiAuthTokens(tokens);
            saveStoredAuthTokens(tokens).catch(() => undefined);
        }
        else {
            clearApiAuthTokens();
            clearStoredAuthTokens().catch(() => undefined);
        }
    };

    const resetUserScopedState = () => {
        userKeyRef.current = null;
        setProfile(null);
        setGoals(null);
        setWorkoutPreferences(defaultWorkoutPreferences);
        setBodyMetrics([]);
        setCurrentSession(null);
        setLatestSummary(null);
        setLatestFeedback(null);
        setLatestFatiguePrediction(null);
        setFatigueHistory([]);
        setHistory([]);
        setSessionStats(null);
        setEntitlements(UNRESTRICTED_ENTITLEMENTS);
    };

    const ensureFreshAccessToken = async () => {
        if (!authTokens?.refreshToken) {
            return false;
        }
        try {
            const next = await refreshAuthToken(authTokens.refreshToken);
            setTokensEverywhere(next);
            return true;
        } catch {
            setTokensEverywhere(null);
            setAuthUser(null);
            return false;
        }
    };

    const hydrateProfileFromUser = (user) => {
        if (!user?.date_of_birth || !user?.height_cm || !user?.weight_kg) {
            return;
        }
        const safeDob = user.date_of_birth;
        const safeHeightCm = Number(user.height_cm);
        const safeWeightKg = Number(user.weight_kg);
        const safeBodyFatPercent = Number(user.body_fat_percent ?? 0);
        const heightM = safeHeightCm / 100;
        const bmi = safeWeightKg / (heightM * heightM);
        setProfile({
            dateOfBirth: safeDob,
            age: computeAgeFromDob(safeDob),
            heightCm: safeHeightCm,
            weightKg: safeWeightKg,
            bodyFatPercent: safeBodyFatPercent,
            bmi: Number.isFinite(bmi) ? Number(bmi.toFixed(1)) : 0,
            avatarUri: user.avatar_url ?? undefined,
        });
    };

    const loadUserLocalState = async (user) => {
        const key = userStorageKey(user);
        userKeyRef.current = key;
        const [storedGoals, storedWorkoutPreferences] = await Promise.all([
            loadStoredGoals(key),
            loadStoredWorkoutPreferences(key),
        ]);
        const accountGoals = goalsFromUser(user);
        const { unsynced, ...localGoals } = storedGoals ?? {};
        const hasLocalGoals = Boolean(storedGoals?.weeklyWorkoutTarget);
        if (hasLocalGoals && (unsynced || !accountGoals)) {
            // Goals set before they were saved to the account, or a save that never arrived.
            setGoals(localGoals);
            pushGoalsToAccount(key, localGoals);
        }
        else {
            setGoals(accountGoals);
            if (accountGoals) {
                saveStoredGoals(key, accountGoals).catch(() => undefined);
            }
        }
        setWorkoutPreferences({
            ...defaultWorkoutPreferences,
            ...(storedWorkoutPreferences ?? {}),
        });
    };

    // The server works out "today" for program days in the account's time zone,
    // so keep it in step with the phone (fire and forget).
    const syncTimeZone = (user) => {
        const zone = deviceTimeZone();
        if (!zone || !user || user.timezone === zone) {
            return;
        }
        updateCurrentUser({ timezone: zone })
            .then((updated) => {
                setAuthUser((current) => (current && current.id === user.id
                    ? { ...current, timezone: updated?.timezone ?? zone }
                    : current));
            })
            .catch(() => undefined);
    };

    const applyAuthenticatedUser = async (user) => {
        setAuthUser(user);
        hydrateProfileFromUser(user);
        syncTimeZone(user);
        await loadUserLocalState(user);
    };

    const loadCurrentUser = async () => {
        try {
            const user = await getCurrentUser();
            await applyAuthenticatedUser(user);
            setLatestError(null);
            return user;
        } catch (error) {
            if (error?.status === 401) {
                const refreshed = await ensureFreshAccessToken();
                if (refreshed) {
                    const user = await getCurrentUser();
                    await applyAuthenticatedUser(user);
                    setLatestError(null);
                    return user;
                }
            }
            throw error;
        }
    };

    // On failure (or a server without the endpoint) the counts fall back to the
    // loaded history, which is all of it when there is no history window.
    const refreshSessionStats = async () => {
        try {
            setSessionStats(await getSessionStats());
        } catch {
            setSessionStats(null);
        }
    };

    const loadHistory = async () => {
        try {
            const sessions = await listSessions();
            const summaries = sessions.map(summaryFromSession);
            setHistory(summaries);
            setLatestError(null);
            await refreshSessionStats();
            return summaries;
        } catch (error) {
            if (error?.status === 401) {
                const refreshed = await ensureFreshAccessToken();
                if (refreshed) {
                    const sessions = await listSessions();
                    const summaries = sessions.map(summaryFromSession);
                    setHistory(summaries);
                    setLatestError(null);
                    await refreshSessionStats();
                    return summaries;
                }
            }
            setLatestError(error?.message || 'Failed to load workout history.');
            return [];
        }
    };

    const loadBodyMetrics = async () => {
        try {
            const items = await listBodyMetricEntries();
            const metrics = items.map(normalizeBodyMetricEntry);
            setBodyMetrics(metrics);
            return metrics;
        } catch (error) {
            if (error?.status === 401) {
                const refreshed = await ensureFreshAccessToken();
                if (refreshed) {
                    const items = await listBodyMetricEntries();
                    const metrics = items.map(normalizeBodyMetricEntry);
                    setBodyMetrics(metrics);
                    return metrics;
                }
            }
            return [];
        }
    };

    // The plan decides what the app shows as locked; the server enforces it.
    // On any failure the previous value is kept (unrestricted until the first
    // answer), so a flaky connection never hides a feature the user has.
    const loadEntitlements = async () => {
        try {
            const next = normalizeEntitlements(await getEntitlements());
            setEntitlements(next);
            return next;
        } catch (error) {
            if (error?.status === 401) {
                const refreshed = await ensureFreshAccessToken();
                if (refreshed) {
                    try {
                        const next = normalizeEntitlements(await getEntitlements());
                        setEntitlements(next);
                        return next;
                    } catch {
                        return null;
                    }
                }
            }
            return null;
        }
    };

    // A plan can change while the app is in the background (an admin sets it,
    // or later a purchase), so check it again whenever the app comes back.
    const loadEntitlementsRef = useRef(loadEntitlements);
    loadEntitlementsRef.current = loadEntitlements;
    useEffect(() => {
        if (!authUser) {
            return undefined;
        }
        const subscription = AppState.addEventListener('change', (state) => {
            if (state === 'active') {
                loadEntitlementsRef.current();
            }
        });
        return () => subscription.remove();
    }, [authUser]);

    useEffect(() => {
        let cancelled = false;

        const hydrateStoredState = async () => {
            if (startupAttempt > 0) {
                setIsHydrating(true);
                setStartupError(null);
            }
            try {
                const [storedThemeMode, storedTokens] = await Promise.all([
                    loadStoredThemeMode(),
                    loadStoredAuthTokens(),
                ]);

                if (cancelled) {
                    return;
                }

                if (storedThemeMode) {
                    setThemeMode(storedThemeMode);
                }

                if (!storedTokens?.refreshToken) {
                    return;
                }

                setAuthTokens(storedTokens);
                setApiAuthTokens(storedTokens);

                let user = null;
                try {
                    user = await getCurrentUser();
                } catch (error) {
                    if (error?.status !== 401) {
                        throw error;
                    }
                    const refreshedTokens = await refreshAuthToken(storedTokens.refreshToken);
                    if (cancelled) {
                        return;
                    }
                    setTokensEverywhere(refreshedTokens);
                    user = await getCurrentUser();
                }

                if (cancelled) {
                    return;
                }

                await applyAuthenticatedUser(user);
                await Promise.all([loadHistory(), loadBodyMetrics(), loadEntitlements()]);
                setLatestError(null);
            } catch (error) {
                if (cancelled) {
                    return;
                }
                const status = Number(error?.status);
                if (status === 0 || status >= 500) {
                    // No connection or a server problem: keep the saved sign-in
                    // and offer Try again, instead of signing the person out.
                    setAuthUser(null);
                    setStartupError(error?.message || NETWORK_ERROR_MESSAGE);
                    return;
                }
                setTokensEverywhere(null);
                setAuthUser(null);
                resetUserScopedState();
            } finally {
                if (!cancelled) {
                    setIsHydrating(false);
                }
            }
        };

        hydrateStoredState();

        return () => {
            cancelled = true;
        };
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [startupAttempt]);

    const login = async (input, optionalPassword) => {
        const email = typeof input === 'string' ? input : input?.email;
        const password = typeof input === 'string' ? optionalPassword : input?.password;
        if (!email || !password) {
            setLatestError('Email and password are required.');
            return null;
        }
        setIsBusy(true);
        try {
            const tokens = await loginUser({ email, password });
            setTokensEverywhere(tokens);
            resetUserScopedState();
            const user = await loadCurrentUser();
            await loadEntitlements();
            await loadHistory();
            await loadBodyMetrics();
            return user;
        } catch (error) {
            setLatestError(error?.message || 'Login failed. Please try again.');
            return null;
        } finally {
            setIsBusy(false);
        }
    };

    const register = async (input, optionalPassword) => {
        const email = typeof input === 'string' ? input : input?.email;
        const password = typeof input === 'string' ? optionalPassword : input?.password;
        const role = typeof input === 'string' ? 'client' : input?.role || 'client';
        const typedName = typeof input === 'string' ? '' : String(input?.displayName ?? '').trim();
        if (!email || !password) {
            setLatestError('Email and password are required.');
            return null;
        }
        setIsBusy(true);
        try {
            const displayName = typedName || email.split('@')[0] || 'CoachVision User';
            const tokens = await registerUser({
                email,
                password,
                displayName,
                role,
            });
            setTokensEverywhere(tokens);
            resetUserScopedState();
            const user = await loadCurrentUser();
            await loadEntitlements();
            await loadHistory();
            await loadBodyMetrics();
            return user;
        } catch (error) {
            setLatestError(error?.message || 'Registration failed. Please try again.');
            return null;
        } finally {
            setIsBusy(false);
        }
    };

    const logout = async () => {
        try {
            if (authTokens?.accessToken) {
                await logoutUser();
            }
        } catch {
            // Logout is best-effort on client side.
        }
        setTokensEverywhere(null);
        setAuthUser(null);
        resetUserScopedState();
    };

    /**
     * Permanently delete the account, then tear down local state exactly like
     * logout so AppLayout redirects to the auth stack.
     *
     * Returns { ok, message } rather than throwing: the caller shows the
     * failure inline in the confirmation sheet (a wrong password is an
     * expected outcome here, not an app-level error).
     */
    const deleteAccount = async (password) => {
        if (!password) {
            return { ok: false, message: 'Enter your password to confirm.' };
        }
        setIsBusy(true);
        try {
            await deleteCurrentUser(password);
            setTokensEverywhere(null);
            setAuthUser(null);
            resetUserScopedState();
            return { ok: true };
        } catch (error) {
            if (error?.status === 403) {
                return { ok: false, message: 'Password is incorrect.' };
            }
            if (error?.status === 409) {
                return {
                    ok: false,
                    message: error?.message || 'This account cannot be deleted.',
                };
            }
            return {
                ok: false,
                message: error?.message || 'Could not delete the account. Check your connection.',
            };
        } finally {
            setIsBusy(false);
        }
    };

    /**
     * Change the password. The server returns fresh tokens for this device and
     * signs every other device out. Returns { ok, message } like deleteAccount.
     */
    const changePassword = async (currentPassword, newPassword) => {
        setIsBusy(true);
        const run = () => requestPasswordChange({ currentPassword, newPassword });
        try {
            let tokens;
            try {
                tokens = await run();
            } catch (error) {
                if (error?.status !== 401 || !(await ensureFreshAccessToken())) {
                    throw error;
                }
                tokens = await run();
            }
            setTokensEverywhere(tokens);
            return { ok: true };
        } catch (error) {
            if (error?.status === 403) {
                return { ok: false, field: 'currentPassword', message: 'Your current password is incorrect.' };
            }
            if (error?.status === 400) {
                return { ok: false, field: 'newPassword', message: 'Choose a new password that is different from your current one.' };
            }
            return {
                ok: false,
                message: error?.message || 'Could not change the password. Check your connection.',
            };
        } finally {
            setIsBusy(false);
        }
    };

    const saveProfile = (payload) => {
        const safeDob = payload.dateOfBirth || '2000-01-01';
        const safeAge = computeAgeFromDob(safeDob);
        const safeHeightCm = payload.heightCm > 0 ? payload.heightCm : 170;
        const safeWeightKg = payload.weightKg > 0 ? payload.weightKg : 70;
        const safeBodyFatPercent = payload.bodyFatPercent >= 0 ? payload.bodyFatPercent : 20;
        const heightM = safeHeightCm / 100;
        const bmi = safeWeightKg / (heightM * heightM);
        const nextProfile = {
            dateOfBirth: safeDob,
            age: safeAge,
            heightCm: safeHeightCm,
            weightKg: safeWeightKg,
            bodyFatPercent: safeBodyFatPercent,
            bmi: Number.isFinite(bmi) ? Number(bmi.toFixed(1)) : 0,
            avatarUri: payload.avatarUri ?? profile?.avatarUri,
        };
        setProfile(nextProfile);
        if (authUser) {
            updateCurrentUser({
                date_of_birth: safeDob,
                height_cm: safeHeightCm,
                weight_kg: safeWeightKg,
                body_fat_percent: safeBodyFatPercent,
            }).catch(() => undefined);
        }
        setBodyMetrics((prev) => {
            if (prev.length > 0)
                return prev;
            const initialMetric = {
                id: `${Date.now()}`,
                date: new Date().toISOString().slice(0, 10),
                weightKg: safeWeightKg,
                bodyFatPercent: safeBodyFatPercent,
            };
            requestCreateBodyMetricEntry({
                date: initialMetric.date,
                weightKg: safeWeightKg,
                bodyFatPercent: safeBodyFatPercent,
            }).catch(() => undefined);
            return [initialMetric];
        });
        return nextProfile;
    };
    // Saves the photo (a small inline JPEG) on the account so it survives restarts and new phones.
    const updateProfileAvatar = async (avatarUri) => {
        const previous = profile?.avatarUri;
        setProfile((prev) => (prev ? { ...prev, avatarUri } : prev));
        try {
            await updateCurrentUser({ avatar_url: avatarUri });
            return { ok: true };
        }
        catch (error) {
            setProfile((prev) => (prev ? { ...prev, avatarUri: previous } : prev));
            return { ok: false, message: error?.message || "Couldn't save your photo. Try again." };
        }
    };
    /** Saves the name on the account and shows it everywhere at once. Returns { ok, message }. */
    const updateDisplayName = async (name) => {
        const trimmed = String(name ?? '').trim();
        if (!trimmed) {
            return { ok: false, message: 'Enter your name.' };
        }
        const run = () => updateCurrentUser({ display_name: trimmed });
        try {
            let updated;
            try {
                updated = await run();
            } catch (error) {
                if (error?.status !== 401 || !(await ensureFreshAccessToken())) {
                    throw error;
                }
                updated = await run();
            }
            setAuthUser((current) => (current ? { ...current, display_name: updated?.display_name ?? trimmed } : current));
            return { ok: true };
        }
        catch (error) {
            return { ok: false, message: error?.message || "Couldn't save your name. Check your connection." };
        }
    };
    const pushGoalsToAccount = (key, next) => {
        saveStoredGoals(key, { ...next, unsynced: true }).catch(() => undefined);
        updateCurrentUser({
            target_weight_kg: next.targetWeightKg,
            target_body_fat_percent: next.targetBodyFatPercent,
            weekly_workout_target: next.weeklyWorkoutTarget,
        })
            .then(() => saveStoredGoals(key, next))
            .catch(() => undefined);
    };
    const saveGoals = (payload) => {
        const next = {
            targetWeightKg: payload.targetWeightKg && payload.targetWeightKg > 0
                ? payload.targetWeightKg
                : profile?.weightKg ?? 68,
            targetBodyFatPercent: payload.targetBodyFatPercent !== undefined && payload.targetBodyFatPercent >= 0
                ? payload.targetBodyFatPercent
                : profile?.bodyFatPercent ?? 18,
            weeklyWorkoutTarget: payload.weeklyWorkoutTarget && payload.weeklyWorkoutTarget > 0 ? payload.weeklyWorkoutTarget : 4,
        };
        setGoals(next);
        pushGoalsToAccount(userKeyRef.current, next);
        return next;
    };
    const addBodyMetricEntry = (payload) => {
        const safeWeight = payload.weightKg > 0 ? payload.weightKg : profile?.weightKg ?? 70;
        const safeBodyFat = payload.bodyFatPercent >= 0 ? payload.bodyFatPercent : profile?.bodyFatPercent ?? 20;
        const date = payload.date || new Date().toISOString().slice(0, 10);
        const tempId = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
        const optimisticEntry = {
            id: tempId,
            date,
            weightKg: safeWeight,
            bodyFatPercent: safeBodyFat,
        };
        setBodyMetrics((prev) => [
            optimisticEntry,
            ...prev,
        ]);
        setProfile((prev) => {
            if (!prev)
                return prev;
            const heightM = prev.heightCm / 100;
            const bmi = safeWeight / (heightM * heightM);
            return {
                ...prev,
                weightKg: safeWeight,
                bodyFatPercent: safeBodyFat,
                bmi: Number.isFinite(bmi) ? Number(bmi.toFixed(1)) : prev.bmi,
            };
        });
        requestCreateBodyMetricEntry({
            date,
            weightKg: safeWeight,
            bodyFatPercent: safeBodyFat,
        })
            .then((saved) => {
                const savedEntry = normalizeBodyMetricEntry(saved);
                setBodyMetrics((prev) => prev.map((item) => (item.id === tempId ? savedEntry : item)));
            })
            .catch((error) => {
                setLatestError(error?.message || 'Body entry saved locally but could not sync.');
            });
    };
    const clearError = () => setLatestError(null);
    const toggleThemeMode = () => {
        setThemeMode((prev) => {
            const next = prev === 'dark' ? 'light' : 'dark';
            saveStoredThemeMode(next).catch(() => undefined);
            return next;
        });
    };
    const saveWorkoutPreferences = (payload) => {
        const next = {
            ...workoutPreferences,
            ...(payload ?? {}),
        };
        if (!['beginner', 'intermediate', 'advanced'].includes(next.difficulty)) {
            next.difficulty = defaultWorkoutPreferences.difficulty;
        }
        setWorkoutPreferences(next);
        saveStoredWorkoutPreferences(userKeyRef.current, next).catch(() => undefined);
        return next;
    };
    const predictFatigue = async ({
        exerciseId,
        userContext = {},
        recentWindowDays = 14,
        silent = false,
    } = {}) => {
        if (!exerciseId) {
            if (!silent) {
                setLatestError('Please choose an exercise first.');
            }
            return null;
        }
        if (!authTokens?.accessToken) {
            if (!silent) {
                setLatestError('Please sign in first.');
            }
            return null;
        }

        const run = () => requestFatiguePrediction({ exerciseId, userContext, recentWindowDays });
        try {
            const prediction = await run();
            setLatestFatiguePrediction(prediction);
            if (!silent) {
                setLatestError(null);
            }
            return prediction;
        } catch (error) {
            let requestError = error;
            if (error?.status === 401) {
                const refreshed = await ensureFreshAccessToken();
                if (refreshed) {
                    try {
                        const prediction = await run();
                        setLatestFatiguePrediction(prediction);
                        if (!silent) {
                            setLatestError(null);
                        }
                        return prediction;
                    } catch (retryError) {
                        requestError = retryError;
                    }
                }
            }
            if (!silent) {
                setLatestError(requestError?.message || "Couldn't check how ready you are. Try again.");
            }
            return null;
        }
    };
    const loadFatigueHistory = async (exerciseId) => {
        if (!exerciseId || !authTokens?.accessToken) {
            return [];
        }
        try {
            const items = await listFatigueHistory(exerciseId);
            setFatigueHistory(items);
            return items;
        } catch (error) {
            if (error?.status === 401) {
                const refreshed = await ensureFreshAccessToken();
                if (refreshed) {
                    const items = await listFatigueHistory(exerciseId);
                    setFatigueHistory(items);
                    return items;
                }
            }
            return [];
        }
    };
    const loadExercises = async () => {
        try {
            const items = await listExercises();
            setAvailableExercises(items);
            return items;
        } catch (error) {
            setLatestError(error?.message || 'Failed to load exercises.');
            return [];
        }
    };

    const startWorkout = async (config) => {
        if (!config?.exerciseName) {
            setLatestError('Please choose an exercise first.');
            return null;
        }
        if (!authTokens?.accessToken) {
            setLatestError('Please sign in first.');
            return null;
        }
        setIsBusy(true);
        try {
            const externalLoadKg = Number(config.readinessContext?.externalLoadKg ?? 0);
            const bodyWeightKg = Number(config.readinessContext?.bodyWeightKg ?? profile?.weightKg ?? 0);
            const created = await createSession({
                exerciseId: config.exerciseName,
                difficulty: config.difficulty || 'beginner',
                targetSets: config.targetSets || 1,
                targetReps: config.targetReps || 1,
                externalLoadKg: Number.isFinite(externalLoadKg) ? externalLoadKg : 0,
                bodyWeightKg: Number.isFinite(bodyWeightKg) && bodyWeightKg > 0 ? bodyWeightKg : null,
                assignmentId: config.assignmentId || null,
            });
            const started = await startSession(created.id);
            const nextSession = {
                config,
                sessionId: started.id,
                startedAt: started.startedAt || new Date().toISOString(),
                fatiguePrediction: config.fatiguePrediction ?? null,
            };
            updateMetrics(defaultMetrics);
            setCurrentSession(nextSession);
            setLatestError(null);
            return nextSession;
        } catch (error) {
            setLatestError(error?.message || 'Unable to start workout session.');
            return null;
        } finally {
            setIsBusy(false);
        }
    };

    // Writes the snapshot and notifies subscribers directly: no setState, so
    // the provider itself never re-renders on a metrics frame.
    const updateMetrics = (metrics) => {
        liveMetricsRef.current = metrics;
        liveMetricsListenersRef.current.forEach((listener) => listener());
    };

    const finishWorkout = async ({ endedSummary = null } = {}) => {
        if (!currentSession)
            return null;
        setIsBusy(true);
        try {
            const liveMetrics = liveMetricsRef.current ?? defaultMetrics;
            const counterSummary = endedSummary?.summary ?? {};
            const exerciseMeta = getExerciseMetadata(currentSession.config.exerciseName);
            const isHoldExercise = exerciseMeta.measurementType === 'hold';
            const fallbackReps = isHoldExercise
                ? Math.round(
                    counterSummary.total_seconds
                    ?? counterSummary.totalSeconds
                    ?? counterSummary.total_hold_time
                    ?? liveMetrics.totalHoldTimeSec
                    ?? liveMetrics.bestHoldSec
                    ?? liveMetrics.holdDurationSec
                    ?? liveMetrics.count
                    ?? 0
                )
                : counterSummary.total_reps
                    ?? counterSummary.totalReps
                    ?? endedSummary?.totalReps
                    ?? liveMetrics.count
                    ?? 0;
            const fallbackScore = Math.min(100, Math.round((liveMetrics.confidence || 0) * 100));
            const ended = await endSession(currentSession.sessionId, {
                totalReps: fallbackReps,
                avgFormScore: fallbackScore,
                externalLoadKg: currentSession.config.readinessContext?.externalLoadKg ?? 0,
                bodyWeightKg: currentSession.config.readinessContext?.bodyWeightKg ?? profile?.weightKg ?? null,
            });
            // The workout is saved now. Feedback and the next prediction are
            // extras: fetch them together (one wait, not two on a slow
            // connection), and never let them fail the save.
            const [feedback, nextFatiguePrediction] = await Promise.all([
                getSessionFeedback(currentSession.sessionId)
                    .then((result) => {
                        setLatestFeedback(result);
                        return result;
                    })
                    .catch(() => null),
                predictFatigue({
                    exerciseId: currentSession.config.exerciseName,
                    userContext: currentSession.config.readinessContext ?? {},
                    recentWindowDays: 14,
                    silent: true,
                }).catch(() => null),
            ]);

            const endedAt = ended.endedAt || new Date().toISOString();
            const startedAt = ended.startedAt || currentSession.startedAt;
            const startedMs = new Date(startedAt).getTime();
            const endedMs = new Date(endedAt).getTime();
            const durationSec = ended.durationSeconds ?? Math.max(1, Math.round((endedMs - startedMs) / 1000));
            const reps = isHoldExercise
                ? Math.round(
                    counterSummary.total_seconds
                    ?? counterSummary.totalSeconds
                    ?? counterSummary.total_hold_time
                    ?? ended.totalReps
                    ?? liveMetrics.totalHoldTimeSec
                    ?? liveMetrics.bestHoldSec
                    ?? liveMetrics.holdDurationSec
                    ?? liveMetrics.count
                    ?? 0
                )
                : counterSummary.total_reps
                    ?? counterSummary.totalReps
                    ?? endedSummary?.totalReps
                    ?? ended.totalReps
                    ?? liveMetrics.count
                    ?? 0;
            const score = feedback?.overallRating
                ?? ended.avgFormScore
                ?? counterSummary.detection_quality
                ?? Math.min(100, Math.round((liveMetrics.confidence || 0) * 100));
            const summary = {
                id: ended.id,
                sessionId: ended.id,
                exerciseId: currentSession.config.exerciseName,
                measurementType: currentSession.config.measurementType ?? exerciseMeta.measurementType,
                metricLabel: currentSession.config.metricLabel ?? exerciseMeta.metricLabel,
                startedAt,
                endedAt,
                durationSec,
                exerciseName: formatExerciseName(currentSession.config.exerciseName),
                difficulty: currentSession.config.difficulty,
                targetSets: currentSession.config.targetSets ?? 1,
                targetReps: currentSession.config.targetReps ?? 1,
                externalLoadKg: ended.externalLoadKg ?? currentSession.config.readinessContext?.externalLoadKg ?? 0,
                bodyWeightKg: ended.bodyWeightKg ?? currentSession.config.readinessContext?.bodyWeightKg ?? null,
                reps,
                score,
                notes: feedback?.summaryText || liveMetrics.feedback,
                feedback,
                fatiguePrediction: nextFatiguePrediction ?? currentSession.fatiguePrediction ?? null,
            };
            setLatestSummary(summary);
            // A concurrent loadHistory() can land between endSession() above and
            // this prepend, and the server list already contains the session we
            // just completed — so drop any existing copy instead of duplicating
            // the key.
            setHistory((prev) => [summary, ...prev.filter((item) => item.id !== summary.id)]);
            refreshSessionStats();
            setCurrentSession(null);
            return summary;
        } catch (error) {
            setLatestError(error?.message || 'Unable to finish workout session.');
            return null;
        } finally {
            setIsBusy(false);
        }
    };

    const userRole = authUser?.role || 'client';
    const isClientRole = userRole === 'client';

    const value = {
        isAuthenticated: Boolean(authUser),
        authUser,
        userRole,
        authTokens,
        profile,
        isHydrating,
        startupError,
        retryStartup: () => setStartupAttempt((attempt) => attempt + 1),
        // Body-profile onboarding only makes sense for clients who work out.
        needsOnboarding: Boolean(authUser) && isClientRole && !profile,
        goals,
        needsGoalsOnboarding: Boolean(authUser) && isClientRole && Boolean(profile) && !goals,
        themeMode,
        workoutPreferences,
        isBusy,
        latestError,
        currentSession,
        availableExercises,
        history,
        // Every completed workout, and how many of them the history window hides.
        sessionCount: sessionStats?.total ?? history.length,
        hiddenSessionCount: sessionStats ? Math.max(0, sessionStats.total - sessionStats.visible) : 0,
        bodyMetrics,
        latestSummary,
        latestFeedback,
        latestFatiguePrediction,
        fatigueHistory,
        entitlements,
        login,
        register,
        logout,
        deleteAccount,
        changePassword,
        ensureFreshAccessToken,
        loadCurrentUser,
        loadHistory,
        loadBodyMetrics,
        loadEntitlements,
        loadExercises,
        predictFatigue,
        loadFatigueHistory,
        saveProfile,
        saveGoals,
        saveWorkoutPreferences,
        updateProfileAvatar,
        updateDisplayName,
        addBodyMetricEntry,
        clearError,
        setLatestError,
        toggleThemeMode,
        startWorkout,
        updateMetrics,
        finishWorkout,
    };
    return (
      <LiveMetricsContext.Provider value={liveMetricsStore}>
        <AppStateContext.Provider value={value}>{children}</AppStateContext.Provider>
      </LiveMetricsContext.Provider>
    );
}

/**
 * Subscribe to live workout metrics without pulling them through AppStateContext.
 * Only components calling this hook re-render when a metrics frame arrives.
 */
export function useLiveMetrics() {
    const store = useContext(LiveMetricsContext);
    if (!store) {
        throw new Error('useLiveMetrics must be used inside AppStateProvider');
    }
    return useSyncExternalStore(store.subscribe, store.getSnapshot, store.getSnapshot);
}

export function useAppState() {
    const context = useContext(AppStateContext);
    if (!context) {
        throw new Error('useAppState must be used inside AppStateProvider');
    }
    return context;
}
