# Step 2: Build the release and upload it

## One-time setup

1. Sign in to Expo (account `ahmadis1`):
   ```
   cd ~/Desktop/coding/coachvision/mobile
   npx eas-cli login
   ```
2. Create the app in Play Console (https://play.google.com/console):
   **Create app** > name `CoachVision` > App > Free > accept the declarations.

## Build the Play file

```
cd ~/Desktop/coding/coachvision/mobile
npx eas-cli build -p android --profile production
```

- This makes an `.aab` file (Android App Bundle), the format Play needs.
- The first time, EAS asks to create an Android signing key. Say **yes**.
  EAS keeps it safe for you. Never delete it: every future update must be
  signed with the same key.
- The version code goes up by 1 on every production build
  (`autoIncrement` in `eas.json`), so Play never rejects an upload as a
  duplicate.
- The build points at the live server and dashboard (the URLs are in
  `eas.json`).

When it finishes, download the `.aab` from the link EAS prints.

## First upload: by hand

Google doesn't let tools upload a brand-new app's first build. Do this one
in the browser:

Play Console > CoachVision > **Testing > Closed testing** > Create track
(or use "Alpha") > **Create new release** > upload the `.aab` > add release
notes (see [5-go-live.md](5-go-live.md)) > Save > Review > Start rollout.

## Later uploads: automatic (optional)

After the first upload, `eas submit` can upload for you:

1. In Google Cloud, create a service account and download its JSON key.
   Expo's guide: https://docs.expo.dev/submit/android/
2. In Play Console > Users and permissions, invite that service account's
   email and give it release permissions for CoachVision.
3. Save the key as `mobile/play-service-account.json`. It is already in
   `mobile/.gitignore`, so git won't commit it. Never send it to anyone.
4. Then for each update:
   ```
   npx eas-cli build -p android --profile production --auto-submit
   ```
   It goes to the **internal** track as a draft (set in `eas.json`). Move
   it to closed testing or production in Play Console.

## Version name for updates

`version` in `mobile/app.json` (now `1.0.0`) is what users see. Raise it for
each public update, for example `1.0.1` for fixes or `1.1.0` for new
features. You don't need to touch the version code.
