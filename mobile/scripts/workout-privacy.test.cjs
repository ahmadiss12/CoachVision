/* global __dirname */
// Run with node --test scripts/workout-privacy.test.cjs from mobile.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const babel = require('@babel/core');

function load(file, mocks = {}) {
    const { code } = babel.transformFileSync(path.join(__dirname, '../src', file), {
        babelrc: false, configFile: false,
        plugins: ['@babel/plugin-transform-react-jsx', '@babel/plugin-transform-modules-commonjs'],
    });
    const result = {};
    new Function('exports', 'require', code)(result, name => mocks[name] ?? {});
    return result;
}
const privacy = load('services/workout-privacy.js');

test('blank, partial and invalid reports never become defaults', () => {
    for (const values of [['', '', ''], ['7', '2', ''], ['', '1', '1'], ['17', '1', '1'], ['8', '0', '2'], ['7', '3', '6']]) {
        const [sleep, soreness, stress] = values;
        assert.equal(privacy.readinessAnswers({ sleep, soreness, stress }), null);
    }
    assert.deepEqual(privacy.readinessAnswers({ sleep: '0', soreness: '1', stress: '5' }),
        { sleepHours: 0, muscleSoreness: 1, stress: 5 });
});

// Render the screen functions with a small hook harness and inert native elements.
function screens(storage = new Map(), id = 'athlete') {
    const permission = load('services/live-permission.js', { 'expo-secure-store': {
        getItemAsync: async key => storage.get(key),
        setItemAsync: async (key, value) => storage.set(key, value),
        deleteItemAsync: async key => storage.delete(key),
    } });
    let index = 0;
    const state = [];
    const requests = [];
    const routes = [];
    const metrics = { count: 0 };
    const app = {
        authUser: { id }, history: [], profile: { weightKg: 80 },
        latestFatiguePrediction: { exerciseId: 'squat', readinessScore: 99 },
        startWorkout: async config => (app.currentSession = { sessionId: 'session', config }),
        predictFatigue: async payload => {
            requests.push(payload);
            return { exerciseId: 'squat', readinessScore: 73, fatigueLevel: 'low' };
        },
        loadFatigueHistory: async () => [],
    };
    const metadata = { getExerciseMetadata: () => ({ metricLabel: 'Reps' }), supportsExternalLoad: () => true, normalizeExerciseId: id => id };
    const mocks = {
        react: {
            createElement: (type, props, ...children) => ({ type, ...props, children }),
            useState(value) {
                const key = index++;
                if (!(key in state)) state[key] = value;
                return [state[key], next => { state[key] = typeof next === 'function' ? next(state[key]) : next; }];
            },
            useCallback: fn => fn, useMemo: fn => fn(), useEffect: () => {},
        },
        'react-native': { StyleSheet: { create: x => x }, Platform: { OS: 'ios' }, Modal: 'modal' },
        'expo-router': { useRouter: () => ({ push() {}, replace(route) { routes.push(route); } }), useLocalSearchParams: () => ({}) },
        '@react-navigation/native': { useIsFocused: () => true, useNavigation: () => ({}) },
        '../state/app-state': { useAppState: () => app, useLiveMetrics: () => metrics },
        'expo-speech': { stop() {} },
        'react-native-webview': { WebView: 'camera' },
        '../state/use-plan': { usePlan: () => ({ can: () => true, canUseExercise: () => true, planForExercise: () => null, limits: {} }) },
        '../theme/colors': { getThemeColors: () => ({}), colors: {} },
        '../constants/exercise-metadata': metadata,
        '../services/live-permission': permission,
        '../services/workout-privacy': privacy,
        '../services/number-input': load('services/number-input.js'),
        '../services/fatigue-plan': load('services/fatigue-plan.js', { '../constants/exercise-metadata': metadata }),
    };
    mocks.react.useRef = value => mocks.react.useState({ current: value })[0];
    const { WorkoutSetupScreen } = load('screens/WorkoutSetupScreen.jsx', mocks);
    const { WorkoutLiveScreen } = load('screens/WorkoutLiveScreen.jsx', mocks);
    function find(label, render = WorkoutSetupScreen) {
        index = 0;
        const visit = item => {
            if (!item || item.visible === false) return;
            if (item.type === label || item.title === label || item.accessibilityLabel === label) return item;
            return (item.children || []).flat(Infinity).map(visit).find(Boolean);
        };
        return visit(render());
    }
    const press = label => find(label).onPress();
    press('Squat');
    function stopCamera() {
        state.length = 0;
        const render = WorkoutLiveScreen().type;
        const camera = find('camera', render);
        assert.match(camera.source.html, /getUserMedia/);
        let stopped = false;
        camera.ref.current = { injectJavaScript: script => { stopped = script.includes('stopWorkoutCamera'); } };
        find('Stop camera and withdraw consent', render).onPress();
        assert.ok(stopped);
        assert.equal(find('camera', render), undefined);
    }
    function enterLive() {
        state.length = 0;
        return WorkoutLiveScreen().type;
    }
    return { app, requests, routes, metrics, find, press, stopCamera, enterLive, live: () => WorkoutLiveScreen().type?.name };
}

test('skip, decline, consent, direct entry and revocation', async () => {
    const { app, requests, press, live, stopCamera } = screens();
    assert.notEqual(live(), 'ConsentedWorkout');
    press('Add readiness check');
    press('Skip readiness');
    await press('Continue without readiness');
    press('Decline and go back');
    assert.equal(app.currentSession, undefined);
    await press('Continue without readiness');
    await press('I agree and allow camera');
    assert.deepEqual(requests, []);
    const session = app.currentSession;
    assert.equal(session.config.readinessContext, null);
    assert.equal(session.config.fatiguePrediction, null);
    assert.equal(live(), 'ConsentedWorkout');
    assert.equal(privacy.hasLiveConsent({ ...session }), false);
    stopCamera();
    assert.notEqual(live(), 'ConsentedWorkout');
});

test('only an explicit complete check sends answers', async () => {
    const { find, press, requests, app } = screens();
    press('Add readiness check');
    find('Sleep hours (0–16)').onChangeText('6,5');
    find('Soreness (1–5)').onChangeText('3');
    assert.equal(find('Save and check readiness').disabled, true);
    find('Stress (1–5)').onChangeText('4');
    assert.equal(requests.length, 0);
    await press('Save and check readiness');
    assert.equal(requests.length, 1);
    assert.deepEqual(requests[0].userContext, { sleepHours: 6.5, muscleSoreness: 3, stress: 4, externalLoadKg: 0, bodyWeightKg: 80 });
    await press('Continue to live workout');
    await press('I agree and allow camera');
    assert.deepEqual(app.currentSession.config.readinessContext, requests[0].userContext);
});

test('remember per account across launches until withdrawn', async () => {
    const storage = new Map();
    const first = screens(storage);
    await first.press('Continue without readiness');
    await first.press('I agree and allow camera');
    const other = screens(storage, 'other');
    await other.press('Continue without readiness');
    assert.equal(other.app.currentSession, undefined);
    const next = screens(storage);
    await next.press('Continue without readiness');
    assert.equal(next.live(), 'ConsentedWorkout');
    next.stopCamera();
    const after = screens(storage);
    await after.press('Continue without readiness');
    assert.equal(after.app.currentSession, undefined);
});

test('ending stops camera before saving and leaves a working retry if the request fails', async () => {
    const screen = screens();
    await screen.press('Continue without readiness');
    await screen.press('I agree and allow camera');
    screen.metrics.count = 3;
    const live = screen.enterLive();
    const camera = screen.find('camera', live);
    let stops = 0;
    camera.ref.current = { injectJavaScript(script) {
        assert.match(script, /stopWorkoutCamera/);
        stops += 1;
    } };
    let calls = 0;
    let complete;
    screen.app.finishWorkout = () => {
        calls += 1;
        assert.ok(stops > 0);
        return new Promise(resolve => { complete = resolve; });
    };

    const end = screen.find('End workout', live).onPress;
    const first = end();
    await end();
    assert.equal(calls, 1);
    assert.equal(screen.find('camera', live), undefined);
    assert.equal(screen.find('End workout', live).disabled, true);
    complete(null);
    await first;
    assert.equal(screen.find('End workout', live).disabled, false);
    assert.deepEqual(screen.routes, []);
    const retry = screen.find('End workout', live).onPress();
    complete({ reps: 3 });
    await retry;
    assert.equal(calls, 2);
    assert.deepEqual(screen.routes, ['/(app)/session-summary']);
});

test('a saved workout resolves while feedback is still loading', async () => {
    let index = 0;
    const state = [];
    let resolveFeedback;
    const feedback = new Promise(resolve => { resolveFeedback = resolve; });
    const noop = () => {};
    const fetchEmpty = async () => [];
    const session = { id: 'saved', startedAt: '2026-12-27T01:00:00Z' };
    const react = {
        createContext: () => ({ Provider: 'provider' }),
        createElement: (type, props, ...children) => ({ type, props, children }),
        useState(initial) {
            const key = index++;
            if (!(key in state)) state[key] = initial;
            return [state[key], next => {
                state[key] = typeof next === 'function' ? next(state[key]) : next;
            }];
        },
        useRef(current) {
            return react.useState({ current })[0];
        },
        useEffect: noop,
        useMemo: fn => fn(),
    };
    const { AppStateProvider } = load('state/app-state.jsx', {
        react,
        '../constants/exercise-metadata': { getExerciseMetadata: () => ({ measurementType: 'reps' }) },
        '../services/api/auth': { loginUser: async () => ({ accessToken: 'test' }) },
        '../services/api/client': { setApiAuthTokens: noop },
        '../services/api/billing': { getEntitlements: fetchEmpty },
        '../services/plan-access': { normalizeEntitlements: x => x },
        '../services/api/sessions': {
            listSessions: fetchEmpty,
            getSessionStats: async () => null,
            createSession: async () => session,
            startSession: async () => session,
            endSession: async () => ({ ...session, totalReps: 4, durationSeconds: 8 }),
            getSessionFeedback: () => feedback,
        },
        '../services/api/users': {
            listBodyMetricEntries: fetchEmpty,
            getCurrentUser: async () => ({
                id: 'test', role: 'client', timezone: Intl.DateTimeFormat().resolvedOptions().timeZone,
            }),
        },
        '../services/local/app-storage': {
            saveStoredAuthTokens: async () => {},
            userStorageKey: user => user.id,
            loadStoredGoals: async () => null,
            loadStoredWorkoutPreferences: async () => null,
        },
    });
    function app() {
        index = 0;
        return AppStateProvider({}).children[0].props.value;
    }
    assert.ok(await app().login('athlete@example.test', 'test password'));
    assert.ok(await app().startWorkout({ exerciseName: 'squat' }));
    const sent = await Promise.race([
        app().finishWorkout(),
        new Promise(resolve => setImmediate(() => resolve(null))),
    ]);
    assert.equal(sent?.reps, 4);
    assert.equal(app().latestSummary.feedback, null);
    assert.equal(app().isBusy, false);
    resolveFeedback({ overallRating: 85, summaryText: 'Feedback arrived' });
    await feedback;
    await Promise.resolve();
    assert.equal(app().latestSummary.score, 85);
    assert.equal(app().history[0].notes, 'Feedback arrived');
});
