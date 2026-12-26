# CoachVision WebSocket contract (v1.1)

See `realtime/contract.py` for `SCHEMA_VERSION` and `WsErrorCode`.

## Endpoint

`WS /v1/ws/live`

Live, observer and chat sockets require a first JSON message `{"type":"auth","token":"<access-token>"}` within 10 seconds. Use WSS in production. Credentials must never appear in URLs. Send the normal start message immediately after authentication.

## Server messages

Every server -> client JSON object includes **`schemaVersion`** (integer, currently `1`).

### Types

- `started` - `{ schemaVersion, type, sessionId }`
- `metrics` - exercise-aware `count` plus `measurementType`/`measurementLabel` (`reps`/`REPS` for dynamic exercises, `hold`/`SEC` for plank and wall sit), raw counter count in `rawCount`, state, angle, feedback, progress, formName, pose confidence, optional XGBoost fields (`formConfidence`, `formProbabilities`, `formSource`), optional hold fields (`holdDurationSec`, `totalHoldTimeSec`, `bestHoldSec`, `completedHolds`), optional `pose` (array of `[x, y, presence]` per landmark for skeleton overlay), optional `voice` (`{ label, text }` for mobile text-to-speech), optional `serverTimingMs`

On the `pose` client path, `pose` is `null` unless the client opts in with
`includePose: true` on `start`: the client already has those landmarks and
draws the skeleton locally, so echoing 33 landmarks back per frame is ~2 KB of
wasted payload and parse time.
- `noPose` - no pose detected this frame, optional `serverTimingMs`
- `resetAck` - counter reset acknowledged
- `ended` - includes raw dispatcher `summary`; the richer mistake review is persisted as session feedback and returned by `GET /v1/sessions/{sessionId}/feedback`
- `error` - `{ schemaVersion, type, sessionId?, message, code }`

### Plan limits

These apply only once early access is switched off (`EARLY_ACCESS=false`).

- `start` for an exercise the user's plan does not include is answered with an
  `error` whose `code` is `PLAN_REQUIRED`. No session is created. An exercise
  from a program assigned by a trainer is allowed when the trainer's plan
  includes it.
- `externalLoadKg` on `start` is ignored for plans without weighted training.
- `formProbabilities` on `metrics` is `null` for plans without the full form
  breakdown. `formName` still names the top fault.
- `WS /v1/ws/observe/{sessionId}` needs the trainer's plan to include live
  monitoring. Otherwise it sends `PLAN_REQUIRED` and closes with code `4402`.
  Observers always receive `formProbabilities`.

### Client messages

- `start` - exerciseName, difficulty, optional targetSets/targetReps, optional sessionId (REST-linked), optional `includePose` (default `false`; echo landmarks back on `metrics`), optional `resume` (default `false`)
- `pose` - sessionId, `landmarks` array from client-side pose detection, optional timestampMs/clientInferenceMs
- `reset` - sessionId
- `end` - sessionId

Only numeric pose input is supported. Do not upload camera frames.

`resume: true` with the same `sessionId` carries on a workout that lost its connection: the count continues from
where it stopped. The server keeps the counters for 15 minutes, in memory. After that, or without `resume`, the
count and the workout's duration start at 0.

When the body is unclear for up to 0.6 seconds, the counters skip those frames and the rep goes on. After that
the rep in progress is dropped.

`formName` is `Correct` unless the counter has a correction for this frame. `feedback` also carries guidance
("Lower with control"), so clients must not judge the form from its words. For squats, `formConfidence` is `null`
while the athlete is not in a squat, because the form model has nothing to judge.

## Post-session mistake review

After a live workout ends, the backend converts dispatcher `rep_metrics` into a `session_feedback` row. The mobile app fetches it from:

`GET /v1/sessions/{sessionId}/feedback`

The response includes:

- `summaryText` - short coach summary.
- `topErrors` - list of wrong things detected, with count and severity.
- `errorBreakdown` - explanation and fix for each issue.
- `actionItems` - prioritized cues for the next workout.

Squat feedback is the most detailed path and can flag shallow depth, very shallow reps, limited range of motion, rushed tempo, and inconsistent depth.
