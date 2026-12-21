import { useState, type FormEvent } from 'react';
import { Link, Navigate, useLocation } from 'react-router-dom';
import { ApiError } from '../api/client';
import { useAuth } from '../auth/AuthContext';
import { emailError } from '../auth/validation';
import { Alert } from '../components/Alert';
import { AuthShell } from '../components/AuthShell';
import { FormField } from '../components/FormField';
import { PasswordField } from '../components/PasswordField';

export interface LoginLocationState {
  from?: string;
  registeredEmail?: string;
}

export function LoginPage() {
  const { state, signIn } = useAuth();
  const { from, registeredEmail } = (useLocation().state ?? {}) as LoginLocationState;
  const [email, setEmail] = useState(registeredEmail ?? '');
  const [password, setPassword] = useState('');
  const [errors, setErrors] = useState<{ email?: string; password?: string }>({});
  const [failure, setFailure] = useState<string>();
  const [submitting, setSubmitting] = useState(false);

  if (state.status === 'authenticated') return <Navigate to={from ?? '/'} replace />;

  async function submit(event: FormEvent) {
    event.preventDefault();
    const found = { email: emailError(email), password: password ? undefined : 'Enter your password.' };
    setErrors(found);
    setFailure(undefined);
    if (found.email || found.password) return;

    setSubmitting(true);
    try {
      await signIn({ email: email.trim(), password });
    } catch (error) {
      const unauthorised = error instanceof ApiError && error.status === 401;
      setFailure(unauthorised ? 'Email or password is incorrect.' : (error as Error).message);
      setSubmitting(false);
    }
  }

  return (
    <AuthShell title="Sign in" lead="Welcome back. Your videos and summaries are where you left them.">
      {registeredEmail && !failure && <Alert tone="success">Account created. Sign in to continue.</Alert>}
      {state.status === 'anonymous' && state.notice && <Alert tone="info">{state.notice}</Alert>}
      {failure && <Alert tone="error">{failure}</Alert>}
      <form onSubmit={submit} noValidate>
        <FormField
          label="Email"
          type="email"
          name="email"
          autoComplete="email"
          value={email}
          onChange={(e) => setEmail(e.target.value)}
          error={errors.email}
        />
        <PasswordField
          label="Password"
          name="password"
          autoComplete="current-password"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          error={errors.password}
        />
        <button type="submit" className="button button-block" disabled={submitting}>
          {submitting ? 'Signing in…' : 'Sign in'}
        </button>
      </form>
      <p className="muted">
        New here? <Link to="/register">Create an account</Link>
      </p>
    </AuthShell>
  );
}
