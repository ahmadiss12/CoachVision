# Step 4: Closed testing (12 testers, 14 days)

Personal developer accounts must run this before Google allows a public
release: **at least 12 testers opted in for 14 days in a row**. If testers
drop below 12, the 14 days start again, so invite about 15 to 20.

## Set it up

1. Play Console > **Testing > Closed testing** > your track > **Testers**.
2. Create an email list with each tester's Gmail address (the account their
   phone uses for Play).
3. Copy the **opt-in link** on that page.
4. Send each tester the message below.
5. Check the tester count every few days on the same page.

## Message to testers

> Hi! I'm launching my fitness app CoachVision on Google Play and need
> testers for 14 days. It's free and takes a few minutes a day.
>
> 1. Open this link on your Android phone and tap "Become a tester":
>    OPT-IN LINK
> 2. Install CoachVision from the Play Store link on that page.
> 3. Create an account and do a short workout every few days (squats or
>    push-ups are enough). Put the phone where it can see your whole body.
> 4. **Please keep the app installed for the full 14 days.**
>
> If something is confusing or broken, send me a screenshot. Thank you!

## What to ask testers after a week

1. Did the rep count match what you did? On which exercise was it wrong?
2. Was anything confusing? On which screen?
3. Did the app ever freeze, crash or show an error?
4. Would you use it again? Why or why not?

Write the answers down. Google asks about your testing when you apply for
production (step 5).

## Tracker

| # | Tester | Gmail | Opted in (date) | Installed | Feedback |
|---|---|---|---|---|---|
| 1 | | | | | |
| 2 | | | | | |
| 3 | | | | | |
| 4 | | | | | |
| 5 | | | | | |
| 6 | | | | | |
| 7 | | | | | |
| 8 | | | | | |
| 9 | | | | | |
| 10 | | | | | |
| 11 | | | | | |
| 12 | | | | | |
| 13 | | | | | |
| 14 | | | | | |
| 15 | | | | | |

Start date: ____  Day 14: ____

## Fixing bugs during the test

You can upload new builds during the 14 days; the count keeps going. Raise
`version` in `mobile/app.json`, build again (step 2), and upload to the same
closed-testing track.
