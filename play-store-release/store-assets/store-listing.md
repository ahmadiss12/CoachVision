# Google Play store listing — CoachVision

Copy each block into Play Console. Character limits are enforced by Google.

---

## App name (max 30)

```
CoachVision
```

Alternative if you want keywords in the name (Play allows it, but keep it clean):

```
CoachVision: AI Form Coach
```

---

## Short description (max 80)

```
AI form coaching that counts your reps and checks your technique in real time.
```

Alternatives:

```
Count reps and check your workout form in real time, using just your camera.
```

```
Your camera counts the reps. The AI watches your form. No equipment needed.
```

---

## Full description (max 4000)

```
CoachVision turns your phone camera into a form coach. Set it down, start your
set, and the app estimates your reps while checking how you actually move.

No wearables. No extra equipment. Just your phone.


WHAT IT DOES

Live rep counting
Your reps are counted as you go, with the current phase of the movement and your
joint angle shown on screen. A skeleton overlay tracks your body in real time so
you can see exactly what the app sees.

Real-time form feedback
CoachVision checks your technique while you train and speaks up when something
slips, with cues like "go deeper" or "keep your chest up". Squats are analysed
by a trained machine-learning model that recognises specific faults, including
shallow depth, forward lean, knees caving inward, heels lifting, and uneven
left-right loading.

Post-workout review
After every session you get a plain-language summary: what you did well, the
issues that came up most often, and a short list of cues to focus on next time.

Recovery and readiness
If you log sleep, soreness and stress, CoachVision combines them with your
recent training load to estimate how ready you are. It suggests whether to push,
hold steady, or take an easier session, and explains the reasoning behind the
number rather than hiding it.

Progress tracking
Review workouts over time. Body measurements and goals are optional.
History and report access depend on your plan.


EXERCISES SUPPORTED

Rep-based: squat, push-up, lunge, deadlift, bicep curl, shoulder press, sit-up,
jumping jack, high knees, mountain climber.

Hold-based: plank, wall sit, timed with a live counter.

Each exercise has beginner, intermediate, and advanced settings, so the depth
and range expected of you changes with your level.


CAMERA AND PRIVACY

Enter your age to confirm you are 13 or older. Live tracking requires your
agreement to camera processing and camera permission. Your phone extracts
numeric pose landmarks. Our server receives the landmarks, timing and session
details to score movement and save results. Workout video and images stay on
your device. You can skip readiness questions and delete your account in Settings.


WORKING WITH A TRAINER

Accepting an invitation lets your coach see your name, email, activity,
workout history, recorded body weight and weight lifted. Coaches can assign
programs, chat and observe live metrics. Administrators can also observe live
metrics without a coach link. Unlink in My coach to end coach access. Report
abuse in chat. Blocking stops messages and ends coaching.


GOOD TO KNOW

- Works best with your whole body in frame and reasonable lighting.
- An internet connection is required during live tracking.
- Counts, form feedback and readiness estimates can be wrong. CoachVision is
  not a medical device and does not diagnose, treat, cure, or prevent any
  medical condition.
  It provides general fitness guidance. Consult a healthcare professional
  for medical advice, diagnosis or treatment.

```

---

## Draft Google Play Data safety and Apple App Privacy labels

Validate each row against the shipped app and its SDKs. On Play, declare data
sent off device, including transient processing. On Apple, start with **linked
to identity** for account-associated records and **App Functionality** for
each row. Evaluate **Product Personalization** for tailored recommendations.
Check both stores’ definitions for each transient field.

| Off-device data | Google Play | Apple | Choice and purpose |
|---|---|---|---|
| Display name, email, account ID | Personal info → Name, Email address, User IDs | Contact Info → Name, Email Address and Identifiers → User ID | Required for account management, sign-in and recovery |
| Age at signup, profile birth date | Personal info → Other info | Other Data Types | Age required for eligibility, birth date optional. Confirm transient age processing and signup agreements |
| Profile picture | Photos and videos → Photos | User Content → Photos or Videos | Optional profile display |
| Height, weight, body fat, sleep, soreness, stress, readiness | Health and fitness → Health info | Health & Fitness → Health | Inputs optional. Check automatic scores even when skipped |
| Pose coordinates, timing, rep angles, loads, exercise history, goals | Health and fitness → Fitness info | Health & Fitness → Fitness | Required for live scoring and workout records. Goals and weight entries optional |
| Coaching chat and reported messages | Messages → Other in-app messages | User Content → Emails or Text Messages | Optional coaching and abuse review |
| Programs, report reasons | App activity → Other user-generated content | User Content → Other User Content | Optional coaching and moderation |
| Coaching links, block actions | App activity → App interactions | Usage Data → Product Interaction | Optional access management and safety |

**Play sharing.** Review email, account IDs, activity, messages and health and
fitness records made available to independent coaches. Mark shared unless a
documented exception applies to that transfer. Check user initiation and
reasonable expectations for ongoing live and historical access separately.
Check each processor’s role and terms. Internal admin access still needs
disclosure in the policy. Use security and fraud prevention purposes where
applicable to reports, blocks and account protection.

**Both stores.** Check whether each category can be skipped across all flows.
Distinguish transient landmarks from retained fitness results. Exclude workout
images only after verifying pose-only transport. Review IP logs, device IDs,
diagnostics, SDK traffic and timing retention before declaring additional
categories, encryption, no advertising or no tracking. See the
[submission checklist](../submission-checklist.md).

---

## Category and contact details

| Field | Value |
|---|---|
| App or game | App |
| Category | Health & Fitness |
| Tags | Fitness, Workout, Personal training |
| Contact email | ahmaisma555@gmail.com |
| Website | `https://web-ahmadiss12s-projects.vercel.app` |
| Phone | Optional, leave blank |

---

## Required URLs

| Field | Value |
|---|---|
| Privacy policy | `https://web-ahmadiss12s-projects.vercel.app/privacy` |
| Account deletion | `https://web-ahmadiss12s-projects.vercel.app/delete-account` |
| Terms of service | `https://web-ahmadiss12s-projects.vercel.app/terms` |
| Support email | ahmaisma555@gmail.com |

Verify all three pages in a signed-out browser before submission.

Use the domain above, **not** the per-deployment URL that `vercel --prod`
prints. Deployment URLs look like `web-ovj85f24m-...vercel.app` and change on
every deploy, so a listing pointing at one would break the next time the site
is deployed. `web-ahmadiss12s-projects.vercel.app` always tracks the current
production deployment.

---

## Graphics checklist

| Asset | Spec | Status |
|---|---|---|
| App icon | 512x512 PNG | Ready — `play-store-icon-512.png` |
| Feature graphic | 1024x500 PNG/JPEG | Ready — `play-feature-graphic-1024x500.png` |
| Phone screenshots | 2-8, min 320px per side, max 2:1 ratio | Ready — 8 in `screenshots/`, 1241x2444 (1.97:1) |
| Promo video | Public or unlisted YouTube URL, ads off | **Needs the YouTube URL** (see below) |

---

## Promo video

The video file stays out of the repo (see `.gitignore`). Upload it to YouTube
as public or unlisted, turn monetization off, and paste the link here and in
Play Console under Main store listing > Video.

```
YouTube URL: TODO
```

---

## When paid plans launch

Review purchases whenever the app receives billing data, including restores.
Declare optional **Financial info → Purchase history** on Play and **Purchases
→ Purchase History** on Apple if collected by that build. Treat plan, order ID,
purchase token and renewal records as linked for account management and app
functionality. Verify processor sharing separately.

Google Play processes the payment itself, so card and bank details are not
collected by the app and are not declared.

**Full description: add before "GOOD TO KNOW"**

```
PLANS

CoachVision is free to use, with unlimited AI-tracked workouts on six
bodyweight exercises. Plus adds every exercise, weighted training, the full
form review, readiness detail, unlimited history and PDF reports. Pro adds
coaching tools for trainers. Subscriptions renew automatically until you
cancel in Google Play.
```

**Other checks**

- Play adds the "In-app purchases" label to the listing by itself.
- The terms (`/terms`) and the updated privacy policy (`/privacy`) must be live
  on the website before the first subscription is sold.
- The in-app paywall must show the price, billing period, trial terms and
  auto-renewal before purchase, with links to the terms and privacy policy.
