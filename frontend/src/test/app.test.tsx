import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { describe, expect, it, vi } from 'vitest';
import { App } from '../App';
import { AuthProvider } from '../auth/AuthContext';
import { readToken, writeToken } from '../auth/tokenStorage';

const USER = { id: 1, name: 'Test Student', email: 'student@example.com', is_active: true, created_at: '2026-01-01T00:00:00Z' };
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });

function mockApi(...responses: (Response | Error)[]) {
  const fetchMock = vi.fn(async (_url: string, _init?: RequestInit) => {
    const next = responses.shift();
    if (!next) throw new Error('unexpected request');
    if (next instanceof Error) throw next;
    return next;
  });
  vi.stubGlobal('fetch', fetchMock);
  return fetchMock;
}

function open(path: string) {
  render(
    <MemoryRouter initialEntries={[path]}>
      <AuthProvider>
        <App />
      </AuthProvider>
    </MemoryRouter>,
  );
  return userEvent.setup();
}

const heading = (name: string | RegExp) => screen.findByRole('heading', { level: 1, name });

describe('routing', () => {
  it('shows the dashboard with empty state and disabled upload to visitors', async () => {
    open('/');
    expect(await heading(/long videos/i)).toBeTruthy();
    expect(screen.getByText('Sign in to see your summaries')).toBeTruthy();
    expect((screen.getByRole('button', { name: 'Choose video' }) as HTMLButtonElement).disabled).toBe(true);
  });

  it('redirects a signed-out visitor from profile to sign in', async () => {
    open('/profile');
    expect(await heading('Sign in')).toBeTruthy();
  });

  it('shows a not found page for unknown paths', async () => {
    open('/nope');
    expect(await heading('Page not found')).toBeTruthy();
  });
});

describe('homepage', () => {
  it('answers the common questions', async () => {
    const user = open('/');
    const question = await screen.findByText('What is the maximum video length and file size?');
    const item = question.closest('details')!;
    expect(item.open).toBe(false);
    await user.click(question);
    expect(item.open).toBe(true);
    expect(item.textContent).toContain('15 minutes and 500 MB');
    expect(document.querySelectorAll('#faq details')).toHaveLength(9);
  });

  it('describes the product in the footer', () => {
    open('/');
    const footer = screen.getByRole('contentinfo');
    expect(footer.textContent).toContain('VidFuse — Multimodal Video Summarization and Analysis');
    expect(document.body.textContent).not.toMatch(/b\.?tech|final-year|student|college|academic/i);
  });

  it('leads visitors to registration', async () => {
    const user = open('/');
    await user.click(screen.getByRole('link', { name: 'Get started' }));
    expect(await heading('Create your account')).toBeTruthy();
  });
});

describe('sign in', () => {
  it('validates before calling the server', async () => {
    const fetchMock = mockApi();
    const user = open('/login');
    await user.click(screen.getByRole('button', { name: 'Sign in' }));
    expect(screen.getByText('Enter your email address.')).toBeTruthy();
    expect(screen.getByText('Enter your password.')).toBeTruthy();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('toggles password visibility', async () => {
    const user = open('/login');
    const input = screen.getByLabelText('Password') as HTMLInputElement;
    expect(input.type).toBe('password');
    await user.click(screen.getByRole('button', { name: 'Show password' }));
    expect(input.type).toBe('text');
  });

  it('stores the token, returns to the requested page, and can log out', async () => {
    const fetchMock = mockApi(json({ access_token: 'test-token', token_type: 'bearer' }), json(USER));
    const user = open('/profile');
    await user.type(await screen.findByLabelText('Email'), USER.email);
    await user.type(screen.getByLabelText('Password'), 'not-a-real-password');
    await user.click(screen.getByRole('button', { name: 'Sign in' }));

    expect(await heading('Your profile')).toBeTruthy();
    expect(readToken()).toBe('test-token');
    expect(fetchMock.mock.calls[1][1]?.headers).toEqual({ Authorization: 'Bearer test-token' });

    await user.click(screen.getByRole('button', { name: 'Log out' }));
    expect(readToken()).toBeNull();
    expect(await heading(/long videos/i)).toBeTruthy();
  });

  it.each([
    ['wrong credentials', json({ detail: 'nope' }, 401), 'Email or password is incorrect.'],
    ['server offline', new TypeError('offline'), /could not reach/i],
    ['server error', json({ detail: 'trace' }, 500), /server had a problem/i],
  ])('reports %s', async (_name, response, message) => {
    mockApi(response);
    const user = open('/login');
    await user.type(screen.getByLabelText('Email'), USER.email);
    await user.type(screen.getByLabelText('Password'), 'not-a-real-password');
    await user.click(screen.getByRole('button', { name: 'Sign in' }));
    expect((await screen.findByRole('alert')).textContent).toMatch(message);
    expect(readToken()).toBeNull();
  });
});

describe('registration', () => {
  async function fill(user: ReturnType<typeof userEvent.setup>, password: string, confirm: string) {
    await user.type(screen.getByLabelText('Full name'), USER.name);
    await user.type(screen.getByLabelText('Email'), USER.email);
    await user.type(screen.getByLabelText('Password'), password);
    await user.type(screen.getByLabelText('Confirm password'), confirm);
    await user.click(screen.getByRole('button', { name: 'Create account' }));
  }

  it('rejects a short or mismatched password', async () => {
    const fetchMock = mockApi();
    await fill(open('/register'), 'short', 'other');
    expect(screen.getByText('Use at least 8 characters.')).toBeTruthy();
    expect(screen.getByText('Passwords do not match.')).toBeTruthy();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('sends name, email and password, then confirms on the sign-in page', async () => {
    const fetchMock = mockApi(json(USER, 201));
    await fill(open('/register'), 'long-enough-1', 'long-enough-1');
    expect(await screen.findByText('Account created. Sign in to continue.')).toBeTruthy();
    expect(JSON.parse(fetchMock.mock.calls[0][1]?.body as string)).toEqual({
      name: USER.name,
      email: USER.email,
      password: 'long-enough-1',
    });
  });

  it('shows field errors returned by the server', async () => {
    mockApi(json({ detail: [{ loc: ['body', 'name'], msg: 'Field required' }] }, 422));
    await fill(open('/register'), 'long-enough-1', 'long-enough-1');
    expect((await screen.findByRole('alert')).textContent).toBe('name: Field required');
  });
});

describe('restoring a session', () => {
  it('loads the profile from a stored token', async () => {
    writeToken('stored');
    mockApi(json(USER));
    open('/profile');
    expect(await heading('Your profile')).toBeTruthy();
  });

  it('discards a rejected token', async () => {
    writeToken('expired');
    mockApi(json({ detail: 'expired' }, 401));
    open('/profile');
    expect(await screen.findByText('Your session ended. Sign in again.')).toBeTruthy();
    expect(readToken()).toBeNull();
  });

  it('keeps the token when the server is offline and allows a retry', async () => {
    writeToken('stored');
    mockApi(new TypeError('offline'), json(USER));
    const user = open('/profile');
    await user.click(await screen.findByRole('button', { name: 'Try again' }));
    expect(await heading('Your profile')).toBeTruthy();
    expect(readToken()).toBe('stored');
  });
});
