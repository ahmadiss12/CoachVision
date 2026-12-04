'use client';

import Link from 'next/link';
import { useRouter, useSearchParams } from 'next/navigation';
import { Suspense, useEffect, useRef, useState } from 'react';
import { useAuth } from '@/lib/auth-context';
import { ErrorBox } from '@/components/ErrorBox';

function LoginForm() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const { login } = useAuth();
  const [email, setEmail] = useState(searchParams.get('email') || '');
  const [password, setPassword] = useState('');
  const [error, setError] = useState(null);
  const [isBusy, setIsBusy] = useState(false);
  const justReset = searchParams.get('reset') === '1';
  const passwordRef = useRef(null);

  useEffect(() => {
    if (justReset) passwordRef.current?.focus();
  }, [justReset]);

  const submit = async (event) => {
    event.preventDefault();
    setError(null);
    setIsBusy(true);
    try {
      const me = await login(email.trim(), password);
      if (me.role === 'client') {
        setError('This dashboard is for trainers and admins. Clients use the mobile app.');
        return;
      }
      router.replace(me.role === 'admin' ? '/admin' : '/clients');
    } catch (err) {
      setError(err?.message || "Couldn't sign in.");
    } finally {
      setIsBusy(false);
    }
  };

  const forgotHref = `/forgot-password${email.trim() ? `?email=${encodeURIComponent(email.trim())}` : ''}`;

  return (
    <main className="login-wrap">
      <form className="login-card" onSubmit={submit}>
        <h1>
          Coach<span>Vision</span>
        </h1>
        <p className="muted">Trainer &amp; admin dashboard. Sign in with your account.</p>
        {justReset ? (
          <p className="notice" role="status">
            Password changed. Sign in with your new password.
          </p>
        ) : null}
        {error ? <ErrorBox style={{ marginBottom: 0 }}>{error}</ErrorBox> : null}
        <div>
          <label className="field" htmlFor="email">
            Email
          </label>
          <input
            id="email"
            className="input"
            type="email"
            autoComplete="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            placeholder="you@example.com"
            required
          />
        </div>
        <div>
          <label className="field" htmlFor="password">
            Password
          </label>
          <input
            id="password"
            ref={passwordRef}
            className="input"
            type="password"
            autoComplete="current-password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="••••••••"
            required
          />
          <Link href={forgotHref} className="link-button" style={{ marginTop: 6 }}>
            Forgot password?
          </Link>
        </div>
        <button className="btn" type="submit" disabled={isBusy}>
          {isBusy ? 'Signing in…' : 'Sign in'}
        </button>
      </form>
    </main>
  );
}

export default function LoginPage() {
  return (
    <Suspense fallback={null}>
      <LoginForm />
    </Suspense>
  );
}
