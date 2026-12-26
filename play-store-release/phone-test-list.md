# Full phone test list

A long list of checks for a real Android phone. Do it before each release,
and after any big change. Each test has a number so you can say "C4 failed".

**(you)** means it needs a person: your body in front of the camera, a
second account, an email inbox, or your own judgement. The rest can be run
over USB with adb.

Use a throwaway account for anything that changes or deletes data (H4, G7),
not your real one.

## A. Layout (phones with back/home buttons at the bottom)

- [ ] A1. On every tab (Home, Workout, Settings, Profile) the tab bar sits above the back/home buttons. Icons and labels are fully visible.
- [ ] A2. No empty band between the page and the tab bar. The last card on Home scrolls fully into view.
- [ ] A3. Workout setup: the "Start live session" bar sits above the back/home buttons.
- [ ] A4. Live workout: Play and End sit above the back/home buttons.
- [ ] A5. Summary, History, Body progress, Goals and Edit profile: the bottom of each page scrolls fully into view.
- [ ] A6. Chat: the message box stays above the keyboard and above the buttons. (you)
- [ ] A7. Light and dark theme: the clock and battery icons at the top stay readable.
- [ ] A8. Turn the phone sideways: the app stays upright (portrait only).

## B. Start-up and sign-in

- [ ] B1. Open the app while signed in: Home appears within about 5 seconds (server awake).
- [ ] B2. Close the app, turn Wi-Fi and data off, open it: "Can't reach CoachVision" with Try again and "You're still signed in." Turn Wi-Fi on, press Try again: Home opens.
- [ ] B3. Force-close and reopen: still signed in.
- [ ] B4. Log out, then log in with a wrong password: a clear error, no crash. Log in with the right one: Home. (you)
- [ ] B5. Sign up a new account: reject ages below 13. At 13+, skip measurements and goals and reach Home. (you)
- [ ] B6. Forgot password: the reset email arrives (needs email set up on Render). (you)

## C. Moving around

- [ ] C1. Each tab opens its page, and the tab you're on is highlighted.
- [ ] C2. Back from History, Body progress, Goals, Edit profile, Change password, My coach, Workout setup and Summary goes to the page you came from.
- [ ] C3. Back on another tab goes to Home. Back on Home closes the app without logging out.
- [ ] C4. Tapping a button twice quickly opens the page once, not twice.
- [ ] C5. Taps react straight away on every page (no half-second delay).

## D. Live workout (no body needed)

- [ ] D1. Workout tab, Start new workout: the exercise list shows photos.
- [ ] D2. Pick Squat: "Choose intensity" and "How you feel today" appear, then Start live session.
- [ ] D3. Fresh install: decline processing consent and confirm the camera stays off. Retry, agree and check the camera permission prompt. Deny it: the app explains why it needs the camera. (you)
- [ ] D4. The AI says "Ready, press Play" within about 8 seconds (after the first download).
- [ ] D5. Play shows "Connecting…" and goes live within about 5 seconds. With nobody in view it says no person is detected.
- [ ] D6. Back before Play leaves at once, without a question.
- [ ] D7. Back after Play asks "End workout?". Back again closes the question and the workout carries on.
- [ ] D8. Leave without saving: History does not change.
- [ ] D9. Press the home button during a workout, then come back: no crash, and the screen says what to do.
- [ ] D10. Lock and unlock the screen during a workout: same as D9.
- [ ] D11. Turn Wi-Fi off during a workout: "Lost the connection to the server. Press Play to carry on."
- [ ] D12. Wi-Fi off, then press Play: within 15 seconds "The server didn't answer…", and Play works again.
- [ ] D13. First workout on a new install: "Downloading the AI" with a progress bar, about 17 MB, only once. (you)

## E. Counting (you, in front of the camera)

- [ ] E1. Squat: 5 reps, the count matches.
- [ ] E2. Push-up: 5 reps, phone on the floor to the side.
- [ ] E3. Lunge: 5 reps.
- [ ] E4. Jumping jacks: 10 reps.
- [ ] E5. High knees: the count goes up while you run in place.
- [ ] E6. Plank: the timer runs while you hold and stops when you drop.
- [ ] E7. Step out of view: it says it can't see you and doesn't count.
- [ ] E8. Finish with half your body out of view: the summary says "Not scored", not 0.
- [ ] E9. Save and finish: the summary shows reps, time and form score. History and Home show the new workout.

## F. After a workout

- [ ] F1. Summary: Back to home and View history both work.
- [ ] F2. History: newest first, and "See full review" opens the details.
- [ ] F3. Home's week ring, streak, form score and workout count match History.
- [ ] F4. Share a daily report from History: Android's share sheet opens with a PDF. (you)

## G. Body, goals and profile

- [ ] G1. Body progress: add a weight. It shows in the list and the chart.
- [ ] G2. Body progress: try to save an empty or silly value. You get a clear message and nothing is saved.
- [ ] G3. Goals: change a goal and save. Home's "Next focus" updates.
- [ ] G4. Edit profile: change height or weight. The BMI preview updates. Cancel keeps the old values; Done saves.
- [ ] G5. Date of birth: the picker opens and the date saves.
- [ ] G6. Change profile photo: the picker opens and the new photo shows. (you)
- [ ] G7. Change password: a wrong current password gives an error, the right one works, and you can log in with the new one. (you)

## H. Settings

- [ ] H1. Switch light/dark: every page stays readable. The choice is kept after closing the app.
- [ ] H2. Change your name and save: Home's greeting updates.
- [ ] H3. Log out goes to the Welcome page. (you)
- [ ] H4. Delete account: Cancel does nothing. Delete forever removes it, and you can't log in after. Use a throwaway account. (you)

## I. Coach and client (you, two accounts)

- [ ] I1. Coach creates an invite code; the client joins with it in My coach.
- [ ] I2. Coach sees the client's workouts and opens one.
- [ ] I3. Chat works both ways.
- [ ] I4. Coach builds a program and assigns it; the client sees it.
- [ ] I5. End coaching asks to confirm; Cancel does nothing.
- [ ] I6. Admin: Delete user and Change role each ask to confirm.

## J. Network

- [ ] J1. Wi-Fi off on Home, then open History: a clear message, no blank page, no crash.
- [ ] J2. Mobile data only, weak signal: pages show loading, then content. Nothing freezes. (you)
- [ ] J3. Leave the app closed for 30 minutes, then open it: it opens within a few seconds (keep-awake). (you)

## K. Accessibility

- [ ] K1. TalkBack on: every button reads a clear name, never just "button". (you)
- [ ] K2. Largest font size: nothing cut off or overlapping on Home, Workout setup, Summary, Profile and the tab bar.
- [ ] K3. Largest display size: same as K2.

## L. Stability

- [ ] L1. Move around the app for 5 minutes: no crash and no slowdown.
- [ ] L2. A call or notification during a workout: the app carries on afterwards. (you)
- [ ] L3. Battery saver on: the live workout still runs smoothly.
- [ ] L4. After an app update, the next open loads it and you stay signed in.
