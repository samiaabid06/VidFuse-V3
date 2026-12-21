import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { App } from '../App';
import { AuthProvider } from '../auth/AuthContext';
import { readToken, writeToken } from '../auth/tokenStorage';

const USER = { id: 1, name: 'Test Student', email: 'student@example.com', is_active: true, created_at: '2026-01-01T00:00:00Z' };
const LIMITS = { max_size_bytes: 1024 * 1024, max_duration_seconds: 900, allowed_extensions: ['.mp4', '.mov', '.webm', '.mkv'] };

const job = (name: string, extra: object = {}) => ({
  id: name,
  status: 'queued',
  stage: null,
  error_message: null,
  created_at: '2026-12-12T02:00:00Z',
  video: { id: name, original_filename: name, size_bytes: 2048, duration_seconds: 75 },
  ...extra,
});

/** A small stand-in for the server: the tests change `jobs` and `status`. */
const server = { jobs: [] as object[], status: 200, total: 0, worker: true };

class FakeXhr {
  static last: FakeXhr | undefined;
  upload: { onprogress?: (event: object) => void } = {};
  onload?: () => void;
  onerror?: () => void;
  onabort?: () => void;
  status = 0;
  responseText = '';
  headers: Record<string, string> = {};
  sent: unknown;
  constructor() {
    FakeXhr.last = this;
  }
  open() {}
  setRequestHeader(name: string, value: string) {
    this.headers[name] = value;
  }
  send(body: unknown) {
    this.sent = body;
  }
  abort() {
    this.onabort?.();
  }
  respond(status: number, body: unknown) {
    this.status = status;
    this.responseText = JSON.stringify(body);
    this.onload?.();
  }
}

beforeEach(() => {
  Object.assign(server, { jobs: [], status: 200, total: 0, worker: true });
  FakeXhr.last = undefined;
  vi.stubGlobal('XMLHttpRequest', FakeXhr);
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string, init?: RequestInit) => {
      const reply = (body: unknown, status = server.status) => new Response(JSON.stringify(body), { status });
      if (url.endsWith('/auth/me')) return reply(USER, 200);
      if (url.endsWith('/videos/limits')) return reply(LIMITS);
      if (url.endsWith('/retry') && init?.method === 'POST') {
        server.jobs = [job('broken.mp4')];
        return reply(server.jobs[0]);
      }
      return reply({ items: server.jobs, total: server.total || server.jobs.length, worker_running: server.worker });
    }),
  );
  writeToken('token');
});

async function openDashboard() {
  render(
    <MemoryRouter>
      <AuthProvider>
        <App />
      </AuthProvider>
    </MemoryRouter>,
  );
  await waitFor(() => expect(button('Choose video').disabled).toBe(false));
  return userEvent.setup({ applyAccept: false });
}

const button = (name: string | RegExp) => screen.getByRole('button', { name }) as HTMLButtonElement;
const video = (name = 'talk.mp4', size = 100, type = 'video/mp4') => new File([new Uint8Array(size)], name, { type });
const choose = (user: ReturnType<typeof userEvent.setup>, file: File) => user.upload(screen.getByTestId('file-input'), file);
const sent = () => waitFor(() => expect(FakeXhr.last).toBeDefined()).then(() => FakeXhr.last!);

describe('uploading', () => {
  it('shows the empty state and the configured limits', async () => {
    await openDashboard();
    expect(await screen.findByText('No uploads yet')).toBeTruthy();
    expect(screen.getByText('MP4, MOV, WEBM, MKV, up to 1.0 MB and 15 minutes.')).toBeTruthy();
  });

  it('reports real progress, then adds the upload to the list', async () => {
    const user = await openDashboard();
    await choose(user, video('my talk.mp4'));
    const xhr = await sent();
    expect(xhr.headers).toMatchObject({
      Authorization: 'Bearer token',
      'Content-Type': 'video/mp4',
      'X-Filename': 'my%20talk.mp4',
    });

    const bar = screen.getByRole('progressbar') as HTMLProgressElement;
    expect(bar.value).toBe(0);
    act(() => xhr.upload.onprogress!({ lengthComputable: true, loaded: 40, total: 100 }));
    expect(bar.value).toBe(0.4);
    expect(screen.getByText('40% sent. Keep this page open.')).toBeTruthy();
    act(() => xhr.upload.onprogress!({ lengthComputable: true, loaded: 100, total: 100 }));
    expect(screen.getByText('All bytes sent. Waiting for the server.')).toBeTruthy();
    expect(screen.queryByText(/was uploaded/)).toBeNull(); // not before the server confirms

    server.jobs = [job('my talk.mp4')];
    act(() => xhr.respond(201, server.jobs[0]));
    expect(await screen.findByText(/my talk\.mp4 was uploaded and queued/)).toBeTruthy();
    expect(await screen.findByText('Queued')).toBeTruthy();
    expect(screen.getByText(/1:15 long, 2 KB/)).toBeTruthy();
  });

  it('accepts a dropped file and fills in a missing content type', async () => {
    await openDashboard();
    fireEvent.drop(screen.getByText('Drop a video here'), { dataTransfer: { files: [video('a.mkv', 10, '')] } });
    expect((await sent()).headers['Content-Type']).toBe('video/x-matroska');
  });

  it('sends the standard content type when the browser reports an unusual one', async () => {
    const user = await openDashboard();
    await choose(user, video('talk.mp4', 100, 'video/x-m4v'));
    expect((await sent()).headers['Content-Type']).toBe('video/mp4');
  });

  it.each([
    ['a wrong type', video('notes.txt', 10, 'text/plain'), /not a supported video/],
    ['an empty file', video('a.mp4', 0), /is empty/],
    ['a file over the limit', video('a.mp4', 1024 * 1024 + 1), /The limit is 1\.0 MB/],
  ])('stops %s before sending it', async (_name, file, message) => {
    const user = await openDashboard();
    await choose(user, file);
    expect((await screen.findByRole('alert')).textContent).toMatch(message);
    expect(FakeXhr.last).toBeUndefined();
  });

  it("shows the server's reason for refusing a file", async () => {
    const user = await openDashboard();
    await choose(user, video());
    const xhr = await sent();
    act(() => xhr.respond(422, { detail: 'The file is damaged or is not a valid video.' }));
    expect((await screen.findByRole('alert')).textContent).toBe('The file is damaged or is not a valid video.');
    expect(button('Choose video').disabled).toBe(false);
  });

  it('reports a lost connection and allows cancelling', async () => {
    const user = await openDashboard();
    await choose(user, video());
    const xhr = await sent();
    act(() => xhr.onerror!());
    expect((await screen.findByRole('alert')).textContent).toMatch(/could not reach/i);

    FakeXhr.last = undefined;
    await choose(user, video());
    await sent();
    await user.click(button('Cancel upload'));
    expect(await screen.findByText('Drop a video here')).toBeTruthy();
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('signs out when the session has expired', async () => {
    const user = await openDashboard();
    server.status = 401;
    await choose(user, video());
    expect(await screen.findByText('Your session ended. Sign in again.')).toBeTruthy();
    expect(readToken()).toBeNull();
    expect(FakeXhr.last).toBeUndefined();
  });

  it('cancels the upload and hides the list on log out', async () => {
    server.jobs = [job('private.mp4')];
    const user = await openDashboard();
    await choose(user, video());
    const abort = vi.spyOn(await sent(), 'abort');
    await user.click(button('Log out'));
    expect(abort).toHaveBeenCalled();
    expect(screen.queryByText('private.mp4')).toBeNull();
    expect(screen.getByText('Sign in to see your summaries')).toBeTruthy();
  });
});

describe('history', () => {
  it('shows a failed job with its reason and retries it', async () => {
    server.jobs = [job('broken.mp4', { status: 'failed', error_message: 'Could not read frames.' })];
    const user = await openDashboard();
    expect(await screen.findByText('Could not read frames.')).toBeTruthy();
    await user.click(button('Retry'));
    expect(await screen.findByText('Queued')).toBeTruthy();
    expect(screen.queryByText('Could not read frames.')).toBeNull();
  });

  it('offers older uploads', async () => {
    server.jobs = [job('a.mp4')];
    server.total = 8;
    await openDashboard();
    expect(await screen.findByRole('button', { name: 'Show more (7 older)' })).toBeTruthy();
  });

  it('offers to try again when the list cannot be loaded', async () => {
    server.status = 500;
    render(
      <MemoryRouter>
        <AuthProvider>
          <App />
        </AuthProvider>
      </MemoryRouter>,
    );
    expect((await screen.findByRole('alert')).textContent).toMatch(/server had a problem/i);
    server.status = 200;
    await userEvent.setup().click(button('Try again'));
    expect(await screen.findByText('No uploads yet')).toBeTruthy();
  });
});

describe('processing states', () => {
  it('shows each state accurately', async () => {
    server.jobs = [
      job('waiting.mp4'),
      job('busy.mp4', { status: 'processing', stage: 'frames' }),
      job('done.mp4', { status: 'completed' }),
      job('bad.mp4', { status: 'failed', error_message: 'Damaged.' }),
    ];
    await openDashboard();
    for (const label of ['Queued', 'Processing', 'Completed', 'Failed']) {
      expect(await screen.findByText(label)).toBeTruthy();
    }
    expect(screen.getByText('Extracting frames…')).toBeTruthy();
    expect(screen.getByText(/Transcript and summary are not available yet/)).toBeTruthy();
    expect(screen.queryByText(/worker is not running/)).toBeNull();
  });

  it('says so when nothing is processing queued videos', async () => {
    server.jobs = [job('waiting.mp4')];
    server.worker = false;
    await openDashboard();
    expect(await screen.findByText(/worker is not running/)).toBeTruthy();
  });

  it('refreshes until the job finishes', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      server.jobs = [job('a.mp4')];
      await openDashboard();
      expect(await screen.findByText('Queued')).toBeTruthy();
      server.jobs = [job('a.mp4', { status: 'completed' })];
      await act(() => vi.advanceTimersByTimeAsync(3_100));
      expect(await screen.findByText('Completed')).toBeTruthy();
    } finally {
      vi.useRealTimers();
    }
  });
});
