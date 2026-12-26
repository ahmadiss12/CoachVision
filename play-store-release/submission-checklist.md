# Submission verification checklist

Complete separately for Android and iOS. Record branch, build number, backend
version, tester, date and redacted evidence. Hold submission for any mismatch
between observed behavior, public pages and [draft labels](store-assets/store-listing.md).

- [ ] Confirm operator identity against the store developer record, support inbox,
  hosting, email and model providers, processing regions, log and backup expiry,
  deletion turnaround and moderation responsibilities with the operator.
- [ ] Open /privacy, /terms, /terms#community-guidelines and /delete-account
  signed out from the listing and app. Check the current text, no login redirect,
  working email links and access before signup and before posting content.
- [ ] Reject missing age and ages under 13. Test 13 and adult registration.
  Check age retention in logs. Skip measurements, goals and readiness separately.
  Confirm no fabricated values are saved. Verify editing and clearing optional inputs.
- [ ] Decline processing consent with OS permission already granted. Deny OS
  permission after consent. Check retry, revocation, workout exit and backgrounding.
  Confirm camera and streaming stay off without both approvals.
- [ ] Inspect release traffic and server logs with synthetic accounts. Confirm
  HTTPS/WSS, numeric pose and timing payloads, no workout JPEG, video or fallback,
  and server rejection of legacy frames. Check raw pose retention separately
  from saved rep metrics and avatar uploads. Recheck 30 fps preview and 15 fps
  scoring on supported iPhones with the existing accuracy regression tests.
- [ ] Compare unlinked, linked, unlinked again and admin views. Check email,
  body weight, lifted load, summaries and live metrics. Unlink as the athlete
  during observation and verify existing and new coach access stops.
- [ ] Confirm terms acceptance before chat, content filtering, report delivery,
  moderator review and response, block enforcement in both directions, link termination,
  a new invitation after unblocking and
  an accessible support contact. Test athlete and trainer accounts.
- [ ] Delete a test account in Settings with password confirmation. Check
  sign-in failure and removal of profile, history, messages, reports, blocks
  and links. Check invitation email retention, exports and backups separately.
  Verify the external email request workflow and the published 30-day commitment.
- [ ] Reconcile permissions, SDK manifests, retained fields, processing purposes,
  tracking and sharing exceptions with both store forms. Review age bands,
  chat rating, health declaration, medical disclaimer, screenshots and reviewer
  access. Use synthetic accounts and keep credentials out of the repository.
- [ ] Verify plan limits, restore, renewal, cancellation and deletion against
  actual billing behavior. Check purchase labels and separate Play cancellation
  instructions before enabling paid plans.

## Store references

- [Play Data safety](https://support.google.com/googleplay/android-developer/answer/10787469)
- [Play Health content and services](https://support.google.com/googleplay/android-developer/answer/16679511)
- [Play Health apps declaration](https://support.google.com/googleplay/android-developer/answer/14738291)
- [Apple App Privacy details](https://developer.apple.com/app-store/app-privacy-details/)
- [Apple review guidelines](https://developer.apple.com/app-store/review/guidelines/)
