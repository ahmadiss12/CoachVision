# CoachVision: Play Store release

Everything needed to get CoachVision from this repo onto Google Play.
Do the steps in order. Each file tells you what to do and how to know
it worked.

| Step | File | What you do | Status |
|---|---|---|---|
| 1 | [1-test-on-phone.md](1-test-on-phone.md) | Check the app on a real Android phone | To do |
| 2 | [2-build-and-upload.md](2-build-and-upload.md) | Build the release file with EAS and upload it | To do |
| 3 | [3-play-console-forms.md](3-play-console-forms.md) | Fill in the store listing and the App content forms | To do |
| 4 | [4-closed-testing.md](4-closed-testing.md) | 12 testers use the app for 14 days in a row | To do |
| 5 | [5-go-live.md](5-go-live.md) | Apply for production and publish | To do |

## What is already ready

| Item | Where |
|---|---|
| App icon 512x512 | `store-assets/play-store-icon-512.png` |
| Feature graphic 1024x500 | `store-assets/play-feature-graphic-1024x500.png` |
| Name, short and full description | `store-assets/store-listing.md` |
| Data safety answers | `store-assets/store-listing.md` |
| Privacy policy (live) | https://web-ahmadiss12s-projects.vercel.app/privacy |
| Account deletion page (live) | https://web-ahmadiss12s-projects.vercel.app/delete-account |
| Android package name | `com.ahmadiss12.coachvision` (in `mobile/app.json`) |
| Build profiles | `mobile/eas.json` (`preview` gives an APK, `production` gives the Play bundle) |
| Expo account and project | owner `ahmadis1`, project id in `mobile/app.json` |

## What is still missing

- **New screenshots.** The 8 in `store-assets/screenshots/` were taken
  before the UX fixes and show old screens, such as "Workout setup". Take
  new ones on the phone during step 1 (see that file).
- **A reviewer account.** Google signs in to check the app, so it needs a
  working email and password. See step 3, "App access".
- **The promo video link** (optional). See `store-assets/store-listing.md`.
- **The Play upload key file** (`play-service-account.json`), only if you
  want `eas submit` to upload for you. See step 2.

## Two things to know before you start

1. **The server sleeps.** The API runs on Render's free plan. After about
   15 minutes with no use it goes to sleep, and the first request then takes
   about a minute. On 4 Dec 2026 the first call took more than 60 seconds,
   then 0.2 seconds after that. Google's reviewer or a tester may see a
   loading screen or an error on first open. Before review starts, either
   open the app yourself first, or move the API to a paid Render plan
   (about $7 a month) so it never sleeps.
2. **New personal developer accounts must run a closed test** with at least
   12 testers for 14 days in a row before Google lets you publish to
   everyone. Plan for about 3 weeks from first upload to public release.

## Branches

Release from `main`. The `subscription-plans` branch adds paid plans and
stays separate until you decide to sell them. Releasing `main` first is
simpler: no payments setup is needed in Play Console.
