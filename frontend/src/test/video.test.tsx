import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { App } from '../App';
import { AuthProvider } from '../auth/AuthContext';
import { writeToken } from '../auth/tokenStorage';

const USER = { id: 1, name: 'Test Student', email: 'student@example.com', is_active: true, created_at: '2026-01-01T00:00:00Z' };
const LIMITS = { max_size_bytes: 1024 * 1024, max_duration_seconds: 900, allowed_extensions: ['.mp4'] };
const MEDIA = {
  width: 1280, height: 720, fps: 30, frame_count: 900, duration_seconds: 30, video_codec: 'h264',
  audio_codec: 'aac', has_audio: true, sampled_frame_count: 30, scene_count: 4,
};
const ANALYSIS = {
  status: 'completed', stage: null, error_message: null, finished_at: '2026-12-12T02:05:00Z',
  scoring_method: 'heuristic', scoring_note: 'Unsupervised: a weighted mix of real signals.',
  transcript_status: 'ok', transcript_language: 'en',
  summary_text: 'The keeper explains how the lamp works.', summary_note: null,
  moments: [
    { index: 0, start: 12, end: 16, score: 0.91, has_keyframe: true, reasons: [{ signal: 'audio_energy', label: 'Loud audio', value: 0.6 }] },
    { index: 1, start: 22, end: 24, score: 0.55, has_keyframe: true, reasons: [] },
  ],
  has_highlight: true, highlight_duration_seconds: 6, warnings: [],
};
const TRANSCRIPT = { status: 'ok', language: 'en', segments: [{ start: 3, end: 6, text: 'Welcome to the lighthouse.' }] };

const job = (extra: object = {}) => ({
  id: 'job1', status: 'completed', stage: null, error_message: null, created_at: '2026-12-12T02:00:00Z',
  video: { id: 'vid1', original_filename: 'tour.mp4', size_bytes: 2_000_000, duration_seconds: 30 },
  analysis: { status: 'completed', stage: null, error_message: null, finished_at: '2026-12-12T02:05:00Z' },
  ...extra,
});

const server = { job: job() as object, analysis: ANALYSIS as object, deleted: false, calls: [] as string[] };

beforeEach(() => {
  Object.assign(server, { job: job(), analysis: ANALYSIS, deleted: false, calls: [] });
  HTMLMediaElement.prototype.play = vi.fn(async () => undefined);
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string, init?: RequestInit) => {
      const method = init?.method ?? 'GET';
      server.calls.push(`${method} ${url}`);
      const reply = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });
      if (url.endsWith('/auth/me')) return reply(USER);
      if (url.endsWith('/videos/limits')) return reply(LIMITS);
      if (url.endsWith('/analysis/capabilities')) return reply({ enabled: true, libraries_installed: false, missing_libraries: ['torch'], trained_checkpoint: false });
      if (url.endsWith('/access-token')) return reply({ token: 'link-token', expires_in: 600 });
      if (method === 'DELETE') {
        server.deleted = true;
        return new Response(null, { status: 204 });
      }
      if (url.endsWith('/analysis/retry')) return reply(server.job);
      if (url.endsWith('/analysis/transcript')) return reply(TRANSCRIPT);
      if (url.endsWith('/analysis')) return reply(server.analysis);
      if (url.endsWith('/media')) return reply(MEDIA);
      if (/\/jobs\/job1$/.test(url)) return server.deleted ? reply({ detail: 'Job not found' }, 404) : reply(server.job);
      if (url.includes('/jobs')) return reply({ items: server.deleted ? [] : [server.job], total: 1, worker_running: true });
      return reply({}, 404);
    }),
  );
  writeToken('token');
});

async function open(path = '/videos/job1') {
  render(
    <MemoryRouter initialEntries={[path]}>
      <AuthProvider>
        <App />
      </AuthProvider>
    </MemoryRouter>,
  );
  return userEvent.setup();
}

describe('video page', () => {
  it('shows the summary, moments, transcript, highlight and downloads from the real results', async () => {
    await open();
    expect(await screen.findByText('The keeper explains how the lamp works.')).toBeTruthy();
    expect(screen.getByText(/taken from the transcript, not newly written/)).toBeTruthy();
    expect(screen.getByText('Processing: Completed')).toBeTruthy();
    expect(screen.getByText('AI analysis: Completed')).toBeTruthy();
    expect(screen.getByText('Unsupervised heuristic')).toBeTruthy();
    expect(screen.getByText('Loud audio')).toBeTruthy();

    const original = await screen.findByLabelText('Original video');
    expect(original.getAttribute('src')).toBe('/api/v1/videos/vid1/stream?token=link-token');
    expect(screen.getByLabelText('Highlight video player').getAttribute('src')).toBe('/api/v1/videos/vid1/highlight?token=link-token');
    expect(screen.getByAltText('Frame from 0:12').getAttribute('src')).toBe('/api/v1/videos/vid1/keyframes/0?token=link-token');

    const downloads = within(screen.getByRole('heading', { name: 'Downloads' }).closest('section')!);
    expect(downloads.getByText('Highlight video (.mp4)').getAttribute('href')).toContain('/download/highlight?token=link-token');
    expect(downloads.getByText('Transcript (.txt)').getAttribute('href')).toContain('/download/transcript?token=link-token');
    expect(downloads.getByText('Summary and moments (.txt)').getAttribute('href')).toContain('/download/summary?');

    expect(screen.getByText('1280 × 720')).toBeTruthy();
    expect(screen.getByText('4')).toBeTruthy(); // scenes
  });

  it('seeks the original video when a moment or a transcript line is clicked', async () => {
    const user = await open();
    const player = (await screen.findByLabelText('Original video')) as HTMLVideoElement;
    await user.click(screen.getByRole('button', { name: '0:12 – 0:16' }));
    expect(player.currentTime).toBe(12);
    await user.click(screen.getByText(/Show 1 lines/));
    await user.click(screen.getByRole('button', { name: '0:03' }));
    expect(player.currentTime).toBe(3);
    expect(screen.getByText('Welcome to the lighthouse.')).toBeTruthy();
  });

  it('shows a long summary completely', async () => {
    const summary = Array.from({ length: 10 }, (_, i) => `Sentence ${i} explains another part of the tour in detail.`).join(' ');
    server.analysis = { ...ANALYSIS, summary_text: summary };
    await open();
    expect(await screen.findByText(summary)).toBeTruthy();
  });

  it('says when there is no speech instead of inventing a summary', async () => {
    server.analysis = { ...ANALYSIS, transcript_status: 'no_speech', summary_text: null, summary_note: 'No speech was detected, so there is no transcript or text summary.' };
    await open();
    expect((await screen.findAllByText(/No speech was detected/)).length).toBeGreaterThan(0);
    expect(screen.queryByText(/taken from the transcript/)).toBeNull();
  });

  it('names the stage while the analysis runs and shows no percentage', async () => {
    server.job = job({ analysis: { status: 'processing', stage: 'transcribe', error_message: null, finished_at: null } });
    server.analysis = { ...ANALYSIS, status: 'processing', moments: [] };
    await open();
    expect(await screen.findByText('Transcribing speech…')).toBeTruthy();
    expect(document.body.textContent).not.toMatch(/\d\s?%/);
    expect(screen.queryByRole('progressbar')).toBeNull();
    expect(screen.queryByText('Summary')).toBeNull();
  });

  it('explains a waiting analysis when the AI libraries are missing', async () => {
    server.job = job({ analysis: { status: 'queued', stage: null, error_message: null, finished_at: null } });
    server.analysis = { ...ANALYSIS, status: 'queued', moments: [] };
    await open();
    expect(await screen.findByText(/missing: torch/)).toBeTruthy();
  });

  it('shows a failed analysis with its reason and retries it', async () => {
    server.job = job({ analysis: { status: 'failed', stage: 'visual', error_message: 'Could not embed the frames.', finished_at: null } });
    server.analysis = { ...ANALYSIS, status: 'failed', moments: [] };
    const user = await open();
    expect(await screen.findByText(/Could not embed the frames\./)).toBeTruthy();
    expect(screen.queryByText('Summary')).toBeNull();
    await user.click(screen.getByRole('button', { name: 'Retry analysis' }));
    await waitFor(() => expect(server.calls).toContain('POST /api/v1/jobs/job1/analysis/retry'));
  });

  it('shows a failed media job with its reason and retries it', async () => {
    server.job = job({ status: 'failed', stage: 'frames', error_message: 'The video could not be decoded.', analysis: null });
    const user = await open();
    expect(await screen.findByText(/The video could not be decoded\./)).toBeTruthy();
    await user.click(screen.getByRole('button', { name: 'Retry' }));
    await waitFor(() => expect(server.calls).toContain('POST /api/v1/jobs/job1/retry'));
  });

  it('asks for confirmation before deleting, and can be cancelled', async () => {
    const user = await open();
    await user.click(await screen.findByRole('button', { name: 'Delete video…' }));
    expect(screen.getByText(/This cannot be undone/)).toBeTruthy();
    await user.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(screen.queryByText(/This cannot be undone/)).toBeNull();
    expect(server.calls.some((call) => call.startsWith('DELETE'))).toBe(false);
  });

  it('deletes after confirmation and returns to the dashboard', async () => {
    const user = await open();
    await user.click(await screen.findByRole('button', { name: 'Delete video…' }));
    await user.click(screen.getByRole('button', { name: 'Delete permanently' }));
    await waitFor(() => expect(server.calls).toContain('DELETE /api/v1/videos/vid1'));
    expect(await screen.findByText('No uploads yet')).toBeTruthy();
  });

  it('offers to try again when the video cannot be loaded', async () => {
    const working = globalThis.fetch;
    let offline = true;
    vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
      if (offline && /\/jobs\/job1$/.test(url)) throw new TypeError('offline');
      return working(url, init);
    }));
    const user = await open();
    expect((await screen.findByRole('alert')).textContent).toMatch(/could not reach/i);
    offline = false;
    await user.click(screen.getByRole('button', { name: 'Try again' }));
    expect(await screen.findByText('The keeper explains how the lamp works.')).toBeTruthy();
  });

  it('shows a clear page for a video that does not exist', async () => {
    server.deleted = true;
    await open();
    expect(await screen.findByText('Video not found')).toBeTruthy();
  });
});

describe('dashboard list', () => {
  it('links to the results and can delete a video after confirmation', async () => {
    const user = await open('/');
    const link = await screen.findByRole('link', { name: 'tour.mp4' });
    expect(link.getAttribute('href')).toBe('/videos/job1');
    expect(screen.getByText('Completed')).toBeTruthy();
    expect(screen.getByRole('link', { name: 'Open results' }).getAttribute('href')).toBe('/videos/job1');
    await user.click(screen.getByRole('button', { name: 'Delete' }));
    expect(screen.getByText(/Delete this video and all its files\?/)).toBeTruthy();
    await user.click(screen.getByRole('button', { name: 'Yes, delete' }));
    await waitFor(() => expect(server.calls).toContain('DELETE /api/v1/videos/vid1'));
    expect(await screen.findByText('No uploads yet')).toBeTruthy();
  });

  it.each([
    ['queued', 'Analysing'],
    ['processing', 'Analysing'],
    ['failed', 'Analysis failed'],
  ])('does not call a video completed while its analysis is %s', async (status, label) => {
    server.job = job({ analysis: { status, stage: null, error_message: null, finished_at: null } });
    await open('/');
    expect(await screen.findByText(label)).toBeTruthy();
    expect(screen.queryByText('Completed')).toBeNull();
  });

  it('retries a failed analysis from the list', async () => {
    server.job = job({ analysis: { status: 'failed', stage: 'visual', error_message: 'Out of memory.', finished_at: null } });
    const user = await open('/');
    expect(await screen.findByText(/AI analysis failed: Out of memory\./)).toBeTruthy();
    await user.click(screen.getByRole('button', { name: 'Retry analysis' }));
    await waitFor(() => expect(server.calls).toContain('POST /api/v1/jobs/job1/analysis/retry'));
  });
});
