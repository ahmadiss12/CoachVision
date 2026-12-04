'use client';

import Link from 'next/link';
import { useRouter, useSearchParams } from 'next/navigation';
import { Suspense, useEffect, useRef, useState } from 'react';
import { requestPasswordReset, resetPassword } from '@/lib/api';
import { ErrorBox } from '@/components/ErrorBox';

const RESEND_SECONDS = 60;

function ForgotPasswordForm() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const [step, setStep] = useState('email'); // email | code
  const [email, setEmail] = useState(searchParams.get('email') || '');
  const [code, setCode] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [error, setError] = useState(null); // page-level problem (e.g. 503, no connection)
  const [fieldErrors, setFieldErrors] = useState({});
  const [info, setInfo] = useState(null);
  const [isBusy, setIsBusy] = useState(false);
  const [resendIn, setResendIn] = useState(0);
  const emailRef = useRef(null);
  const codeRef = useRef(null);
  const passwordRef = useRef(null);
  const confirmRef = useRef(null);
  const stepChanged = useRef(false);

  useEffect(() => {
    if (resendIn <= 0) return undefined;
    const timer = setTimeout(() => setResendIn((value) => value - 1), 1000);
    return () => clearTimeout(timer);
  }, [resendIn]);

  // Focus follows the step, so keyboard and screen reader users land on the next thing to fill in.
  useEffect(() => {
    if (!stepChanged.current) return;
    (step === 'code' ? codeRef : emailRef).current?.focus();
  }, [step]);

  const goToStep = (next) => {
    stepChanged.current = true;
    setStep(next);
  };

  const sendCode = async (event) => {
    event?.preventDefault();
    const trimmed = email.trim();
    if (!/^\S+@\S+\.\S+$/.test(trimmed)) {
      setFieldErrors({ email: 'Enter the email address you sign in with.' });
      emailRef.current?.focus();
      return;
    }
    setIsBusy(true);
    setError(null);
    setFieldErrors({});
    try {
      const reply = await requestPasswordReset(trimmed);
      setInfo(
        step === 'code'
          ? 'We sent a new code. Only the newest code works.'
          : `${reply?.detail || 'If an account uses that email, we sent it a 6-digit code.'} It expires in 15 minutes. Check your spam folder too.`,
      );
      setResendIn(RESEND_SECONDS);
      setCode('');
      if (step !== 'code') goToStep('code');
      else codeRef.current?.focus();
    } catch (err) {
      setError(err?.message || "Couldn't send the code. Check your connection and try again.");
    } finally {
      setIsBusy(false);
    }
  };

  const submitReset = async (event) => {
    event.preventDefault();
    const problems = {};
    if (!/^\d{6}$/.test(code.trim())) problems.code = 'Enter the 6-digit code from the email.';
    if (newPassword.length < 6) problems.newPassword = 'Use at least 6 characters.';
    else if (confirmPassword !== newPassword) problems.confirmPassword = "The two passwords don't match.";
    if (Object.keys(problems).length) {
      setFieldErrors(problems);
      (problems.code ? codeRef : problems.newPassword ? passwordRef : confirmRef).current?.focus();
      return;
    }
    setIsBusy(true);
    setError(null);
    setFieldErrors({});
    try {
      await resetPassword({ email: email.trim(), code: code.trim(), newPassword });
      const params = new URLSearchParams({ email: email.trim(), reset: '1' });
      router.replace(`/login?${params}`);
    } catch (err) {
      if (err?.status === 400) {
        setFieldErrors({ code: err.message });
        // An expired or used-up code can't be fixed by retyping: offer a new one right away.
        if (/expired|request a new/i.test(err.message)) setResendIn(0);
        codeRef.current?.focus();
      } else {
        setError(err?.message || "Couldn't change the password. Check your connection and try again.");
      }
      setIsBusy(false);
    }
  };

  const fieldProps = (name) => ({
    'aria-invalid': fieldErrors[name] ? true : undefined,
    'aria-describedby': fieldErrors[name] ? `${name}-error` : undefined,
  });

  const fieldError = (name) =>
    fieldErrors[name] ? (
      <p id={`${name}-error`} className="field-error">
        {fieldErrors[name]}
      </p>
    ) : null;

  return (
    <main className="login-wrap">
      <div className="login-card">
        <h1>
          Coach<span>Vision</span>
        </h1>
        <div>
          <h2 className="section-title" style={{ marginBottom: 4 }}>
            Forgot password
          </h2>
          <p className="muted">
            {step === 'email'
              ? "Enter your account's email. We'll send you a 6-digit code."
              : 'Enter the code from the email and choose a new password.'}
          </p>
        </div>
        {error ? <ErrorBox style={{ marginBottom: 0 }}>{error}</ErrorBox> : null}

        {step === 'email' ? (
          <form onSubmit={sendCode} noValidate style={{ display: 'grid', gap: 16 }}>
            <div>
              <label className="field" htmlFor="reset-email">
                Email
              </label>
              <input
                id="reset-email"
                ref={emailRef}
                className="input"
                type="email"
                autoComplete="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@example.com"
                {...fieldProps('email')}
              />
              {fieldError('email')}
            </div>
            <button className="btn" type="submit" disabled={isBusy}>
              {isBusy ? 'Sending…' : 'Send code'}
            </button>
          </form>
        ) : (
          <form onSubmit={submitReset} noValidate style={{ display: 'grid', gap: 16 }}>
            <p className="notice" role="status">
              {info}
            </p>
            <p className="muted">
              Code sent to <b style={{ color: 'var(--text)' }}>{email.trim()}</b>
            </p>
            <div>
              <label className="field" htmlFor="reset-code">
                6-digit code
              </label>
              <input
                id="reset-code"
                ref={codeRef}
                className="input"
                inputMode="numeric"
                autoComplete="one-time-code"
                maxLength={6}
                value={code}
                onChange={(e) => setCode(e.target.value.replace(/\D/g, ''))}
                placeholder="123456"
                {...fieldProps('code')}
              />
              {fieldError('code')}
            </div>
            <div>
              <label className="field" htmlFor="reset-new-password">
                New password
              </label>
              <input
                id="reset-new-password"
                ref={passwordRef}
                className="input"
                type="password"
                autoComplete="new-password"
                value={newPassword}
                onChange={(e) => setNewPassword(e.target.value)}
                placeholder="At least 6 characters"
                {...fieldProps('newPassword')}
              />
              {fieldError('newPassword')}
            </div>
            <div>
              <label className="field" htmlFor="reset-confirm-password">
                Confirm new password
              </label>
              <input
                id="reset-confirm-password"
                ref={confirmRef}
                className="input"
                type="password"
                autoComplete="new-password"
                value={confirmPassword}
                onChange={(e) => setConfirmPassword(e.target.value)}
                placeholder="Type it again"
                {...fieldProps('confirmPassword')}
              />
              {fieldError('confirmPassword')}
            </div>
            <button className="btn" type="submit" disabled={isBusy}>
              {isBusy ? 'Saving…' : 'Change password'}
            </button>
            <div className="row between" style={{ flexWrap: 'wrap' }}>
              <button
                type="button"
                className="link-button"
                onClick={() => sendCode()}
                disabled={isBusy || resendIn > 0}
              >
                {resendIn > 0 ? `Resend code in ${resendIn}s` : 'Resend code'}
              </button>
              <button
                type="button"
                className="link-button"
                onClick={() => {
                  setCode('');
                  setError(null);
                  setFieldErrors({});
                  setInfo(null);
                  setResendIn(0);
                  goToStep('email');
                }}
              >
                Use another email
              </button>
            </div>
          </form>
        )}

        <Link href={`/login${email.trim() ? `?email=${encodeURIComponent(email.trim())}` : ''}`} className="link-button" style={{ alignSelf: 'center' }}>
          Back to sign in
        </Link>
      </div>
    </main>
  );
}

export default function ForgotPasswordPage() {
  return (
    <Suspense fallback={null}>
      <ForgotPasswordForm />
    </Suspense>
  );
}
