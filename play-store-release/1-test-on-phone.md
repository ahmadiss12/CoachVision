# Step 1: Test on a real Android phone

The browser tests can't check these. Do them on a real phone before you
build the release.

## Get the app on the phone

Easiest: build a test APK and install it.

```
cd ~/Desktop/coding/coachvision/mobile
npx eas-cli build -p android --profile preview
```

When it finishes, EAS shows a link and a QR code. Open it on the phone,
download the APK and install it. You may need to allow "Install unknown
apps" for your browser. This build talks to the live server, so it behaves
like the real release.

Expo Go also works for a quick look (`npx expo start`, then scan the QR
code), but test the APK before release.

## Checklist

The short list is below. For a full pass (about 80 checks: layout, back
button, network, accessibility, coach accounts), use
[phone-test-list.md](phone-test-list.md).

Tick each one. If something fails, write down the screen and what happened.

### Camera and counting
- [ ] First live workout on a new install: the screen shows "Downloading the AI" with a progress bar (about 17 MB, once). Play stays off until it's ready. The next live workout says "Ready, press Play" within a few seconds.
- [ ] Turn off Wi-Fi and data during that first download: after about 30 seconds it says the download stopped, with Try again.
- [ ] Squat: stand with your whole body in view and do 5 reps. The count matches.
- [ ] Push-up: 5 reps, phone on the floor to the side. The count matches.
- [ ] Plank: hold for 20 seconds. The timer counts while you hold and stops when you drop.
- [ ] Step out of the camera view. The app says it can't see you; it does not count.
- [ ] Finish a set with your body half out of view. The summary says "Not scored", not 0.
- [ ] Deny camera permission the first time. The app explains why it needs the camera and how to allow it.

### Pop-ups and the share sheet
- [ ] Coach: End coaching with a client. A confirm pop-up appears, and Cancel does nothing.
- [ ] Admin: Delete user and Change role each ask to confirm first.
- [ ] Share a daily report. Android's share sheet opens with the PDF.

### Android back button
- [ ] From every main screen, back goes to the screen you came from.
- [ ] During a live workout, after pressing Play, press back. It asks "End workout?". Check that Keep going carries on counting, Save and finish shows the summary, and Leave without saving adds nothing to History.
- [ ] Before pressing Play, back leaves straight away without asking.
- [ ] On Home, back closes the app; it does not log you out.

### Accessibility
- [ ] Turn on TalkBack (Settings > Accessibility). Every button reads a clear name; nothing says just "button".
- [ ] Set font size and display size to the largest. No text is cut off or overlapping on Home, Workout setup, Summary or Profile.
- [ ] Switch the theme in the app's Settings between light and dark. Every screen stays readable both ways.

### Everyday use
- [ ] Sign up, log out, log in.
- [ ] Forgot password: the reset email arrives. This only works if Render has `EMAIL_PROVIDER` set to `resend` or `brevo`, with `EMAIL_FROM` and the API key. If no email comes, set those first.
- [ ] Turn on airplane mode and open the app. It shows "Can't reach CoachVision" with Try again, and you're still signed in afterwards.
- [ ] Leave the app closed for 30 minutes, then open it. It opens in a few seconds (the keep-awake job stops the server sleeping).
- [ ] Delete account from Settings works and you can't log in after.

## Take the store screenshots

While you test, take 4 to 8 screenshots on the phone (power + volume down).
Good screens to show:

1. Home with a workout done
2. Workout list (exercise photos)
3. Choose intensity ("How you feel today")
4. Live workout with the skeleton and rep count
5. Session summary
6. Workout history
7. Body progress
8. Coach: a client's workouts (optional)

Sign in with the demo account (`coachvision@example.com`, see step 3) so
the screenshots show realistic data, not your real name. Put the files in
`store-assets/screenshots/` and delete the old ones. Play's rules: PNG or
JPEG, each side at least 320 px, the long side no more than twice the short
side. Phone screenshots usually pass as they are.
