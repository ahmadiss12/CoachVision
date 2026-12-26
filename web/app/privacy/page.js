import Link from 'next/link';

// Published publicly in the Play Store listing; data requests arrive here.
const CONTACT_EMAIL = 'ahmaisma555@gmail.com';
const LAST_UPDATED = '23 December 2026';

const DESCRIPTION =
  'How CoachVision collects, uses, stores, and deletes your personal and fitness data.';

export const metadata = {
  title: 'Privacy Policy | CoachVision',
  description: DESCRIPTION,
  openGraph: {
    title: 'CoachVision Privacy Policy',
    description: DESCRIPTION,
    url: '/privacy',
    siteName: 'CoachVision',
    type: 'website',
  },
};

export default function PrivacyPolicyPage() {
  return (
    <main className="legal-wrap">
      <Link href="/privacy" className="logo">
        Coach<span>Vision</span>
      </Link>

      <h1>Privacy Policy</h1>
      <p className="updated">Last updated: {LAST_UPDATED}</p>

      <p>
        CoachVision is a fitness coaching app that uses your phone camera to count
        repetitions and give feedback on exercise form. This policy explains what
        data we collect, why we collect it, who it is shared with, and how you can
        delete it.
      </p>

      <div className="callout">
        <strong>Live tracking is your choice.</strong> Before your first live workout we ask
        for consent to process movement data and request camera access. We remember
        consent for your account on this device until you withdraw it or the scope changes. Your phone
        turns workout images into numeric body landmarks. The app sends those points,
        timestamps, processing times and session details to our server for rep counting
        and form feedback. Workout images and video stay on your device. We save
        results such as rep counts and joint angles in your workout history.
      </div>

      <h2>1. Privacy contact</h2>
      <p>
        For any CoachVision privacy question
        or request, contact <a href={`mailto:${CONTACT_EMAIL}`}>{CONTACT_EMAIL}</a>.
      </p>

      <h2>2. Data we collect</h2>
      <table>
        <thead>
          <tr>
            <th>Category</th>
            <th>What it includes</th>
            <th>Why</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Account</td>
            <td>Email, password, display name, user ID, role, age and agreement to the terms and privacy policy at registration</td>
            <td>To check the 13+ age requirement and secure your account</td>
          </tr>
          <tr>
            <td>Profile</td>
            <td>
              Time zone and language. Optional details include date of birth, height,
              body weight, body-fat percentage, goals and an uploaded profile photo
            </td>
            <td>To personalise targets and calculate BMI</td>
          </tr>
          <tr>
            <td>Health &amp; fitness</td>
            <td>
              Workout sessions, exercise type, repetitions, hold durations, form
              scores, joint angles and range of motion per repetition, session
              duration, and any weight lifted
            </td>
            <td>To count reps, score form, and show your history</td>
          </tr>
          <tr>
            <td>Wellbeing inputs</td>
            <td>
              Optional sleep hours, soreness and stress ratings
            </td>
            <td>To estimate readiness and recommend your next session</td>
          </tr>
          <tr>
            <td>Camera-derived data</td>
            <td>
              Joint coordinates, visibility estimates and timing data
            </td>
            <td>To count repetitions and detect form errors</td>
          </tr>
          <tr>
            <td>Purchases</td>
            <td>
              If you subscribe: your plan, subscription status, renewal date, and the
              purchase token and order ID that Google Play issues. We never receive your
              card or bank details.
            </td>
            <td>To give you the features you paid for, on any device you sign in to</td>
          </tr>
          <tr>
            <td>Coaching and safety</td>
            <td>
              Coach invitations, training programs, chat messages, block records and
              reports including the message and reason you submit
            </td>
            <td>To connect coaches and athletes, deliver training plans and messages, and investigate abuse</td>
          </tr>
        </tbody>
      </table>

      <p>
        Our hosting and delivery providers receive connection details such as IP
        addresses when you sign in, download model files or use the service.
      </p>

      <h2>3. Device permissions</h2>
      <ul>
        <li>
          <strong>Camera</strong> — required for live workout tracking. Used only while
          a workout screen is open, with on-device pose detection and server analysis as described above.
        </li>
        <li>
          <strong>Photos</strong> — if you choose to set a profile picture, you pick one
          image with your phone&apos;s photo picker. The app receives only that image and
          has no access to the rest of your photos.
        </li>
      </ul>
      <p>
        You can decline tracking, select Withdraw live analysis consent in Settings, tap Stop camera during a
        workout or turn off camera access in device
        settings. Live tracking needs the camera. You can still review your history.
      </p>

      <h2>4. How your data is used</h2>
      <ul>
        <li>To count repetitions and give real-time form feedback during workouts.</li>
        <li>To produce post-workout summaries and track progress over time.</li>
        <li>To estimate training readiness and suggest your next session.</li>
        <li>
          To share your workout results with a trainer, but only if you have an active
          coaching link with them.
        </li>
        <li>To secure accounts and keep the service working correctly.</li>
      </ul>
      <p>
        Your data is not sold, rented, or used for advertising or profiling unrelated
        to the app&apos;s coaching features.
      </p>

      <h2>5. Who your data is shared with</h2>
      <p>
        Accept a coaching invitation only if you want to share the information below.
        Athletes can unlink a coach in My coach. This ends linked access but cannot
        recall information already seen or copied. Blocking also ends coaching and stops
        messages and new links. Unblocking requires a new invitation to reconnect.
      </p>
      <table>
        <thead>
          <tr>
            <th>Recipient</th>
            <th>Purpose</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Your trainer</td>
            <td>
              A linked coach can see your display name, email, activity, assigned
              programs, messages and workout history, including body weight and
              weight lifted when recorded. They can observe live metrics such as
              reps, hold times, joint angles, form cues and session summaries.
            </td>
          </tr>
          <tr>
            <td>Google (Google Play)</td>
            <td>
              Sells and bills subscriptions. Google handles your payment details under its
              own privacy policy; we receive only the purchase information described
              above.
            </td>
          </tr>
          <tr>
            <td>CoachVision administrators</td>
            <td>
              Administrators can manage accounts and observe live metrics and
              summaries without a coaching link. Observation can include numeric
              pose data when available. Observers do not receive camera video.
              We automatically check messages before delivery for prohibited content.
              Administrators may review reported messages and report details to
              investigate abuse and take action under our{' '}
              <Link href="/terms#community-guidelines">community guidelines</Link>.
            </td>
          </tr>
          <tr>
            <td>Email delivery provider</td>
            <td>Receives your email address and reset code to deliver password resets</td>
          </tr>
          <tr>
            <td>Render</td>
            <td>Hosts the application server and database</td>
          </tr>
          <tr>
            <td>Vercel</td>
            <td>Hosts this website and the trainer dashboard</td>
          </tr>
          <tr>
            <td>Expo (EAS)</td>
            <td>Builds the app and delivers app updates</td>
          </tr>
          <tr>
            <td>jsDelivr and Google (Cloud Storage)</td>
            <td>
              Deliver the on-device pose-detection model to your app. These providers
              receive your IP address as part of that download, in the same way any
              website request does. They do not receive your workout or account data.
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        We may also disclose data where required by law, or to protect the rights and
        safety of users.
      </p>

      <h2>6. International transfers</h2>
      <p>
        Our service providers operate data centres in various countries, so your data
        may be processed outside your country of residence.
      </p>

      <h2>7. How long we keep data</h2>
      <p>
        We keep account details, optional profile entries, workouts, readiness
        history, coaching records and messages until account deletion.
        Unlinking alone does not erase your history. We use reports and block
        records to investigate misconduct and enforce communication restrictions.
        Google retains its own purchase records under its policies.
      </p>

      <h2>8. Deleting your account and data</h2>
      <div className="callout">
        <p>
          You can delete your account at any time from{' '}
          <strong>Settings &rarr; Delete my account</strong> inside the app. You will be
          asked to confirm your password.
        </p>
        <p style={{ marginBottom: 0 }}>
          Full instructions, including how to request deletion by email, are on the{' '}
          <Link href="/delete-account">account deletion page</Link>.
        </p>
      </div>
      <p>
        In-app deletion permanently removes your account record, profile, body measurements,
        workout and repetition history, session feedback, readiness predictions, and
        coaching links. It cannot be undone. Messages you sent to a
        trainer are removed together with your account. Deletion also removes
        chat blocks involving your account and reports tied to deleted messages.
      </p>
      <p>
        Deleting your account does not cancel a Google Play subscription. Cancel it in
        Google Play first, as described in the <Link href="/terms">terms of service</Link>.
      </p>
      <p>
        A coach’s invitation may still contain your email. Contact us about
        invitations or other records held separately from your account.
        Backups taken before deletion may persist for a short period in our hosting
        provider&apos;s routine backup rotation before being overwritten.
      </p>

      <h2>9. Your rights</h2>
      <p>
        Depending on where you live, you may have the right to access, correct, export,
        or delete your personal data, and to object to or restrict its processing. You
        can view and edit most of your data directly in the app, and request deletion
        using the steps above. For any other request, contact{' '}
        <a href={`mailto:${CONTACT_EMAIL}`}>{CONTACT_EMAIL}</a>.
      </p>

      <h2>10. Security</h2>
      <p>
        Passwords are stored only as salted cryptographic hashes — never in a readable
        form. Traffic between the app and our server is encrypted in transit using
        HTTPS and secure WebSockets, and access to your data requires a valid signed
        authentication token. No system can be guaranteed completely secure, but we
        take reasonable measures to protect your information.
      </p>

      <h2>11. Children</h2>
      <p>
        Enter your age at signup to confirm you are at least 13. We check it
        without saving it to your profile. Date of birth is optional. We do not knowingly
        collect data from children under 13. If you believe a child has provided us with personal
        data, contact us and we will delete it.
      </p>

      <h2>12. Changes to this policy</h2>
      <p>
        We may update this policy as the app evolves. The &ldquo;last updated&rdquo;
        date at the top will always reflect the current version, and significant
        changes will be highlighted in the app.
      </p>

      <h2>13. Contact</h2>
      <p>
        Questions, requests, or complaints:{' '}
        <a href={`mailto:${CONTACT_EMAIL}`}>{CONTACT_EMAIL}</a>
      </p>

      <div className="foot">
        <Link href="/terms">Terms of service</Link> ·{' '}
        <Link href="/delete-account">Account deletion</Link>
      </div>
    </main>
  );
}
