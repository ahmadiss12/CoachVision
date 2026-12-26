import Link from 'next/link';

// Published publicly; linked from the app, the plans screen and the Play listing.
const CONTACT_EMAIL = 'ahmaisma555@gmail.com';
const LAST_UPDATED = '23 December 2026';
const MANAGE_SUBSCRIPTIONS_URL = 'https://play.google.com/store/account/subscriptions';

const DESCRIPTION =
  'The terms for using CoachVision, including Plus and Pro subscriptions, billing, cancellation and refunds.';

export const metadata = {
  title: 'Terms of Service | CoachVision',
  description: DESCRIPTION,
  openGraph: {
    title: 'CoachVision Terms of Service',
    description: DESCRIPTION,
    url: '/terms',
    siteName: 'CoachVision',
    type: 'website',
  },
};

export default function TermsPage() {
  return (
    <div className="legal-wrap">
      <Link href="/terms" className="logo">
        Coach<span>Vision</span>
      </Link>

      <h1>Terms of Service</h1>
      <p className="updated">Last updated: {LAST_UPDATED}</p>

      <p>
        These terms apply when you use the CoachVision app and website. By creating an
        account or using CoachVision you agree to them. If you do not agree, please do
        not use the app. How we handle your data is described in the{' '}
        <Link href="/privacy">privacy policy</Link>.
      </p>

      <div className="callout warn">
        <strong>CoachVision is not a medical device.</strong> It does not diagnose,
        treat, cure or prevent disease. Rep counts, form feedback, readiness scores
        and suggested targets are estimates for general fitness and can be wrong.
        They are not medical advice. Consult a healthcare professional for medical
        advice, diagnosis or treatment and before starting a new exercise programme.
        Stop exercising if you feel pain, dizziness or shortness of breath.
      </div>

      <h2>1. CoachVision support</h2>
      <p>
        Contact CoachVision at{' '}
        <a href={`mailto:${CONTACT_EMAIL}`}>{CONTACT_EMAIL}</a>.
      </p>

      <h2>2. Who can use CoachVision</h2>
      <p>
        You must confirm you are at least 13 years old. If you are under the age of majority where
        you live, you need permission from a parent or guardian, and they must agree to
        these terms on your behalf, including for any purchase.
      </p>

      <h2>3. Your account</h2>
      <ul>
        <li>Give accurate information and keep it up to date.</li>
        <li>Keep your password private. You are responsible for activity on your account.</li>
        <li>An account is for one person. Do not share it or sell it.</li>
        <li>
          Tell us at <a href={`mailto:${CONTACT_EMAIL}`}>{CONTACT_EMAIL}</a> if you think
          someone else has accessed your account.
        </li>
      </ul>

      <h2>4. Training safely</h2>
      <p>
        You choose when, where and how hard to train, and you do so at your own risk.
        Place your phone so your whole body is in view and the space around you is clear.
        Do not rely on CoachVision to judge whether an exercise or weight is safe for you.
      </p>

      <h2>5. Trainers and clients</h2>
      <ul>
        <li>
          A client links to a trainer only by accepting their invitation, and either side
          can end the link at any time. While linked, the trainer can see the
          athlete’s name, email, live metrics, workout history, recorded body weight,
          weight lifted and coaching messages. Athletes can unlink in My coach.
          Administrators can observe live metrics without a coaching link.
        </li>
        <li>
          Trainers are independent. They are responsible for the programmes and advice
          they give. We do not check trainers&apos; qualifications.
        </li>
        <li>
          Trainers must treat client data confidentially and use it only to coach that
          client.
        </li>
      </ul>

      <h2 id="community-guidelines">6. Community guidelines</h2>
      <p>These rules apply to messages, profiles and training programs.</p>
      <ul>
        <li>Respect boundaries. Do not harass, threaten, discriminate or shame anyone.</li>
        <li>Do not share sexual, exploitative, violent or illegal material. Never solicit inappropriate contact with minors.</li>
        <li>Do not impersonate others, send spam, promote unsafe training or share someone else’s personal information without permission.</li>
        <li>Do not evade blocks, plan limits or security controls, access another account, scrape data or resell the service.</li>
      </ul>
      <p>
        Use Report on a received message to flag abuse before leaving the chat.
        Block user stops messages and ends coaching. After unblocking, you need
        a new invitation to reconnect. To unlink without blocking, choose
        Disconnect coach in My coach.
        You can also email <a href={`mailto:${CONTACT_EMAIL}`}>{CONTACT_EMAIL}</a>.
        Include the account involved and approximate time. Leave out passwords
        and unrelated health information.
      </p>
      <p>
        We filter messages before delivery. Administrators may review reported messages and reasons, remove abusive
        content, restrict access or suspend accounts for violations.
      </p>

      <h2>7. Your data and content</h2>
      <p>
        Your workout data and messages belong to you. You allow us to store and process
        them only to run CoachVision for you, as set out in the{' '}
        <Link href="/privacy">privacy policy</Link>. You can delete your account and data
        at any time; see the <Link href="/delete-account">account deletion page</Link>.
      </p>

      <h2>8. Plans and subscriptions</h2>
      <p>
        CoachVision has a free plan and paid subscriptions, Plus and Pro, that add
        features. What each plan includes is shown on the Plans screen in the app and on
        the trainer dashboard.
      </p>

      <h3>Early access</h3>
      <p>
        While CoachVision is in early access, paid features may be free to use. You are
        never charged unless you choose to subscribe yourself. Before features that are
        free during early access require a subscription, we will tell you in the app at
        least 14 days in advance.
      </p>

      <h3>Buying a subscription</h3>
      <ul>
        <li>
          Subscriptions in the Android app are sold and billed by Google Play, using the
          payment method in your Google account. Google Play&apos;s terms also apply to
          the purchase. We never see your card or bank details.
        </li>
        <li>
          The price, billing period (monthly or yearly), and any taxes are shown in Google
          Play before you confirm. Prices can differ between countries.
        </li>
        <li>
          A subscription belongs to your CoachVision account, so it works wherever you
          sign in to that account.
        </li>
      </ul>

      <h3>Automatic renewal</h3>
      <p>
        Subscriptions renew automatically at the end of each billing period, and Google
        Play charges the then-current price, until you cancel.
      </p>

      <h3>Free trials</h3>
      <p>
        Some subscriptions may start with a free trial. Its length is shown before you
        start it. Unless you cancel before the trial ends, the subscription begins and
        you are charged automatically when the trial ends. Free trials are limited to
        one per person.
      </p>

      <h3>Cancelling</h3>
      <ul>
        <li>
          You can cancel at any time in Google Play: open the Play Store app, tap your
          profile picture, then <strong>Payments &amp; subscriptions &rarr;
          Subscriptions</strong>, choose CoachVision and tap Cancel. On the web, use{' '}
          <a href={MANAGE_SUBSCRIPTIONS_URL}>Google Play subscriptions</a>.
        </li>
        <li>
          After cancelling, you keep the paid features until the end of the period you
          already paid for, and you are not charged again.
        </li>
        <li>
          <strong>
            Uninstalling the app or deleting your CoachVision account does not cancel a
            subscription.
          </strong>{' '}
          Cancel it in Google Play first.
        </li>
      </ul>

      <h3>Refunds</h3>
      <p>
        Because payments are processed by Google Play, refund requests are handled under
        Google Play&apos;s refund policy, and you can request one from your Google Play
        order history. If you have a
        problem with a purchase, you can also contact us at{' '}
        <a href={`mailto:${CONTACT_EMAIL}`}>{CONTACT_EMAIL}</a>. Nothing in these terms
        limits any right to a refund that the law where you live gives you.
      </p>

      <h3>Price changes</h3>
      <p>
        If the price of your subscription changes, Google Play notifies you before the
        new price applies, and you can cancel before it does.
      </p>

      <h3>When a subscription ends</h3>
      <ul>
        <li>Your account returns to the free plan. Nothing is deleted.</li>
        <li>
          Features of the paid plan lock again. Workout history older than the free
          plan&apos;s history window is hidden, not deleted, and comes back if you
          subscribe again.
        </li>
        <li>
          Trainers keep all their existing clients and programs, but cannot add more than
          the free plan allows. Exercises that a trainer&apos;s plan unlocked for their
          clients through assigned programs return to each client&apos;s own plan.
        </li>
      </ul>

      <h3>Changes to plans</h3>
      <p>
        We may change what a plan includes as the app develops. If a change removes
        something important from a plan you are paying for, we will tell you in advance,
        and you can cancel. Promotional or gifted access lasts for the period stated when
        it is given.
      </p>

      <h2>9. The service</h2>
      <p>
        CoachVision is under active development. We may change, add or remove features,
        and the service may sometimes be unavailable, for example during maintenance. We
        do not promise that it will always be available or free of errors, and automated
        results such as rep counts and form scores may be inaccurate.
      </p>

      <h2>10. Ending your use</h2>
      <p>
        You can stop using CoachVision and delete your account at any time. We may
        suspend or close an account that seriously or repeatedly breaks these terms. If
        we close your account for any other reason, we will refund the unused part of a
        subscription you paid for.
      </p>

      <h2>11. Ownership</h2>
      <p>
        The app, website, design, form-analysis models and the CoachVision name belong to
        us. We give you a personal, non-transferable right to use them under these terms.
        Do not copy, modify or reverse engineer them except where the law allows it.
      </p>

      <h2>12. Liability</h2>
      <p>
        To the extent the law allows, CoachVision is provided &ldquo;as is&rdquo;, and we
        are not liable for indirect or consequential losses, or for injuries resulting
        from exercise you choose to do. Our total liability to you is limited to the
        amount you paid us in the 12 months before the claim. Nothing in these terms
        excludes liability that cannot legally be excluded, or affects your rights as a
        consumer under the law where you live.
      </p>

      <h2>13. Changes to these terms</h2>
      <p>
        We may update these terms. The &ldquo;last updated&rdquo; date above shows the
        current version. If a change is significant, we will tell you in the app before it
        takes effect. If you keep using CoachVision after that, the new terms apply.
      </p>

      <h2>14. Governing law</h2>
      <p>
        These terms are governed by the laws of Lebanon. This does not take away the
        protection of the mandatory consumer laws of the country where you live.
      </p>

      <h2>15. Contact</h2>
      <p>
        Questions about these terms: <a href={`mailto:${CONTACT_EMAIL}`}>{CONTACT_EMAIL}</a>
      </p>

      <div className="foot">
        <Link href="/privacy">Privacy policy</Link> ·{' '}
        <Link href="/delete-account">Account deletion</Link>
      </div>
    </div>
  );
}
