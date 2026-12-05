# Step 5: Go live

## Apply for production

After 14 days with 12 or more testers, Play Console shows **Apply for
production** on the Dashboard. Google asks short questions about the test.
Answer from your notes in step 4:

- **How you recruited testers:** friends, classmates or gym members, invited by email.
- **How they used the app:** workouts with the camera, the readiness check,
  history, body progress, and coach features.
- **What feedback you got and what you changed:** list 2 or 3 real fixes.
- **Why the app is ready:** tested on real phones, crashes fixed, privacy
  policy and account deletion live.

Google usually answers within about 7 days. If it says no, it explains
why. Run the test longer, fix what it asks, and apply again.

## Release notes (max 500 characters)

Paste this in "What's new in this release" for version 1.0.0:

```
Welcome to CoachVision!
- Your phone camera counts reps and checks your form as you train
- 12 exercises, from squats and push-ups to planks and wall sits
- A daily check-in tells you how hard to train today
- A clear summary after every workout, with tips for next time
- History, body progress and goals in one place
- Train with a coach: plans, reviews and chat
Your video never leaves your phone.
```

## Publish

Play Console > **Production > Create new release** > add the latest `.aab`
(or promote the closed-testing release) > release notes > **Start rollout
to production**.

Start with a **staged rollout of 20%**. If there are no crashes after 2 or 3
days (Play Console > Quality > Android vitals), raise it to 100%.

## After launch

- Check the keep-awake job still runs (repo > Actions > Keep API awake), so new users don't wait a minute on first open.
- Check Android vitals and reviews every week.
- Before you turn on paid plans (`subscription-plans` branch), set up Google
  Play Billing and a payments profile in Play Console.
