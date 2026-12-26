# Step 3: Play Console forms

Play Console > CoachVision > **Policy and programs > App content**. Google
won't review the app until every item here is done.

## Store listing

**Grow users > Store presence > Main store listing.** Copy the text from
`store-assets/store-listing.md`:

| Field | Use |
|---|---|
| App name | `CoachVision` |
| Short description | first block in store-listing.md |
| Full description | the long block in store-listing.md |
| App icon | `store-assets/play-store-icon-512.png` |
| Feature graphic | `store-assets/play-feature-graphic-1024x500.png` |
| Phone screenshots | the new ones from step 1 |
| Category | Health & Fitness |
| Email | the contact email in store-listing.md (check it is right, see below) |
| Website | https://web-ahmadiss12s-projects.vercel.app |

**Check the email.** `store-listing.md` and the privacy page use
`ahmaisma555@gmail.com`. Make sure that is your real inbox. Google and users
will write to it.

## App content answers

| Form | Answer |
|---|---|
| Privacy policy | https://web-ahmadiss12s-projects.vercel.app/privacy |
| App access | **All or some functionality is restricted.** Give a reviewer login (see below). |
| Ads | **No**, the app has no ads. |
| Content rating | Disclose coach chat, user-generated content, reporting and blocking. Use the actual questionnaire result. |
| Target audience | Select intended age groups from 13 upwards. Verify local teen requirements and exclude under-13s. |
| News app | No |
| Data safety | Validate the [draft labels](store-assets/store-listing.md) with the [submission checklist](submission-checklist.md). Account deletion URL: https://web-ahmadiss12s-projects.vercel.app/delete-account |
| Government app | No |
| Financial features | None |
| Health apps | Declare activity and fitness. Review weight management, sleep and stress options against actual features. Include the medical disclaimer. |
| Advertising ID | **No**, the app doesn't use it. |

## Reviewer account (App access)

The reviewer account is already on the live server, with a profile, goals,
six weeks of body progress and four workouts:

- Email: `coachvision@example.com` (`example.com` is reserved, so the
  address can never belong to anyone else)
- Password: in `play-store-release/reviewer-login.txt` on your Mac. That file
  is not in git because the repo is public.

In App access, add:
- Username: the email above
- Password: the password
- Instructions:
  "Sign in with the details above. To try a workout, open Workout, pick
  Squat, accept camera processing and camera permission, then stand with your whole body in
  the camera view. The app sends numeric pose data for scoring. Workout
  video stays on the phone. You can skip measurements, goals and readiness."

Don't change this password while the app is in review. Use the same account
for the store screenshots, so they show real-looking data and not your name.

Don't use your own account or an admin account for this.
