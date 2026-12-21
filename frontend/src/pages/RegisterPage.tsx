import { useState, type FormEvent } from 'react';
import { Link, Navigate, useNavigate } from 'react-router-dom';
import * as api from '../api/auth';
import { useAuth } from '../auth/AuthContext';
import { emailError, nameError, newPasswordError } from '../auth/validation';
import { PASSWORD_MIN_LENGTH } from '../api/contract';
import { Alert } from '../components/Alert';
import { AuthShell } from '../components/AuthShell';
import { FormField } from '../components/FormField';
import { PasswordField } from '../components/PasswordField';

export function RegisterPage() {
  const { state } = useAuth();
  const navigate = useNavigate();
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [confirm, setConfirm] = useState('');
  const [errors, setErrors] = useState<{
    name?: string;
    email?: string;
    password?: string;
    confirm?: string;
  }>({});
  const [failure, setFailure] = useState<string>();
  const [submitting, setSubmitting] = useState(false);

  if (state.status === 'authenticated') return <Navigate to="/" replace />;

  async function submit(event: FormEvent) {
    event.preventDefault();

    const found = {
      name: nameError(name),
      email: emailError(email),
      password: newPasswordError(password),
      confirm: confirm === password ? undefined : 'Passwords do not match.',
    };

    setErrors(found);
    setFailure(undefined);
    if (Object.values(found).some(Boolean)) return;

    setSubmitting(true);
    try {
      await api.register({
        name: name.trim(),
        email: email.trim(),
        password,
      });
      navigate('/login', { state: { registeredEmail: email.trim() } });
    } catch (error) {
      setFailure((error as Error).message);
      setSubmitting(false);
    }
  }

  return (
    <AuthShell title="Create your account" lead="Upload videos and keep their summaries, highlights and transcripts in one private place.">
      {failure && <Alert tone="error">{failure}</Alert>}
      <form onSubmit={submit} noValidate>
        <FormField
          label="Full name"
          type="text"
          name="name"
          autoComplete="name"
          maxLength={100}
          value={name}
          onChange={(e) => setName(e.target.value)}
          error={errors.name}
        />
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
          autoComplete="new-password"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          error={errors.password}
          hint={`At least ${PASSWORD_MIN_LENGTH} characters, including a letter and a number.`}
        />
        <PasswordField
          label="Confirm password"
          name="confirm"
          autoComplete="new-password"
          value={confirm}
          onChange={(e) => setConfirm(e.target.value)}
          error={errors.confirm}
        />
        <button type="submit" className="button button-block" disabled={submitting}>
          {submitting ? 'Creating account…' : 'Create account'}
        </button>
      </form>
      <p className="muted">
        Already registered? <Link to="/login">Sign in</Link>
      </p>
    </AuthShell>
  );
}
