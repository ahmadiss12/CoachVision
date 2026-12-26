import Link from 'next/link';

const CONTACT_EMAIL = 'ahmaisma555@gmail.com';
const LAST_UPDATED = '23 December 2026';

const DESCRIPTION =
  'The terms for using CoachVision, including training safety, coaching and community guidelines.';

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
        these terms on your behalf.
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
        <li>Do not evade blocks or security controls, access another account, scrape data or resell the service.</li>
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

      <h2>8. Ending your use</h2>
      <p>
        You can stop using CoachVision at any time. To remove your account, follow
        the <Link href="/delete-account">deletion instructions</Link>. Contact us
        at <a href={`mailto:${CONTACT_EMAIL}`}>{CONTACT_EMAIL}</a> with questions.
      </p>

      <div className="foot">
        <Link href="/privacy">Privacy policy</Link> ·{' '}
        <Link href="/delete-account">Account deletion</Link>
      </div>
    </div>
  );
}
