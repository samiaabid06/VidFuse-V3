import { useEffect, useRef, useState, type DragEvent } from 'react';
import { Link } from 'react-router-dom';
import { ApiError } from '../api/client';
import { fetchUploadLimits, uploadVideo, type UploadLimits } from '../api/videos';
import { useAuth } from '../auth/AuthContext';
import { readToken } from '../auth/tokenStorage';
import { formatSize } from '../format';
import { Alert } from './Alert';

// Sent instead of the browser's own answer, which on Windows comes from the registry and can be
// empty or unusual (such as video/x-m4v for an .mp4). The server checks the file's contents.
const MIME_BY_EXTENSION: Record<string, string> = {
  '.mp4': 'video/mp4',
  '.mov': 'video/quicktime',
  '.webm': 'video/webm',
  '.mkv': 'video/x-matroska',
};

const extensionOf = (name: string) => name.slice(name.lastIndexOf('.')).toLowerCase();

/** A quick check for instant feedback. The server repeats it and also checks the contents. */
function problemWith(file: File, limits: UploadLimits): string | undefined {
  if (!limits.allowed_extensions.includes(extensionOf(file.name))) {
    return `${file.name} is not a supported video. Use ${limits.allowed_extensions.join(', ')}.`;
  }
  if (file.size === 0) return `${file.name} is empty.`;
  if (file.size > limits.max_size_bytes) {
    return `${file.name} is ${formatSize(file.size)}. The limit is ${formatSize(limits.max_size_bytes)}.`;
  }
}

const describeLength = (seconds: number) =>
  seconds % 60 === 0 ? `${seconds / 60} minutes` : `${seconds} seconds`;

type Phase =
  | { step: 'idle'; error?: string; done?: string }
  | { step: 'uploading'; name: string; fraction: number };

export function UploadPanel({ onUploaded }: { onUploaded: () => void }) {
  const { state, expireSession } = useAuth();
  const userId = state.status === 'authenticated' ? state.user.id : null;
  const [limits, setLimits] = useState<UploadLimits>();
  const [phase, setPhase] = useState<Phase>({ step: 'idle' });
  const [dragging, setDragging] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const upload = useRef<AbortController | null>(null);

  useEffect(() => {
    setPhase({ step: 'idle' });
    const token = readToken();
    if (userId !== null && token) {
      fetchUploadLimits(token).then(setLimits, () => setLimits(undefined));
    }
    // Leaving the page or signing out cancels an upload in progress.
    return () => upload.current?.abort();
  }, [userId]);

  async function start(files: FileList | null) {
    const token = readToken();
    if (userId === null || !token || !files?.length || upload.current) return;
    if (files.length > 1) return setPhase({ step: 'idle', error: 'Add one video at a time.' });
    const file = files[0];
    const controller = new AbortController();
    upload.current = controller;
    setPhase({ step: 'uploading', name: file.name, fraction: 0 });

    try {
      // Asked again each time: it confirms the session before a long upload starts.
      const current = await fetchUploadLimits(token);
      setLimits(current);
      const problem = problemWith(file, current);
      if (problem) return setPhase({ step: 'idle', error: problem });
      if (controller.signal.aborted) return setPhase({ step: 'idle' });

      await uploadVideo(
        token,
        file,
        MIME_BY_EXTENSION[extensionOf(file.name)] ?? file.type,
        (fraction) => setPhase({ step: 'uploading', name: file.name, fraction }),
        controller.signal,
      );
      setPhase({ step: 'idle', done: file.name });
      onUploaded();
    } catch (error) {
      if ((error as Error).name === 'AbortError') setPhase({ step: 'idle' });
      else if (error instanceof ApiError && error.status === 401) expireSession();
      else setPhase({ step: 'idle', error: (error as Error).message });
    } finally {
      upload.current = null;
    }
  }

  const ready = userId !== null && phase.step === 'idle';
  const onDrag = (event: DragEvent) => {
    event.preventDefault(); // otherwise the browser opens a dropped file
    setDragging(ready);
  };

  return (
    <section id="summarize" className="upload" aria-labelledby="upload-title">
      <h2 id="upload-title">Summarize a video</h2>
      {state.status === 'anonymous' && state.notice && <Alert tone="info">{state.notice}</Alert>}
      {phase.step === 'idle' && phase.error && <Alert tone="error">{phase.error}</Alert>}
      {phase.step === 'idle' && phase.done && (
        <Alert tone="success">
          {phase.done} was uploaded and queued for processing.
        </Alert>
      )}
      <div
        className={`dropzone${dragging ? ' dropzone-active' : ''}`}
        onDragEnter={onDrag}
        onDragOver={onDrag}
        onDragLeave={(event) => {
          if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false);
        }}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          void start(event.dataTransfer.files);
        }}
      >
        <svg viewBox="0 0 48 48" width="48" height="48" aria-hidden="true">
          <rect x="4" y="10" width="40" height="28" rx="5" fill="none" stroke="currentColor" strokeWidth="2.5" />
          <path d="M20 17.5v13l11-6.5z" fill="currentColor" />
        </svg>

        {phase.step === 'uploading' ? (
          <>
            <p className="dropzone-title upload-name" role="status">
              {phase.fraction < 1 ? `Uploading ${phase.name}` : `Checking ${phase.name}`}
            </p>
            <progress
              className="upload-progress"
              aria-label="Upload progress"
              max={1}
              value={phase.fraction}
            />
            <p className="muted">
              {phase.fraction < 1
                ? `${Math.floor(phase.fraction * 100)}% sent. Keep this page open.`
                : 'All bytes sent. Waiting for the server.'}
            </p>
            <button type="button" className="button button-quiet" onClick={() => upload.current?.abort()}>
              Cancel upload
            </button>
          </>
        ) : (
          <>
            <p className="dropzone-title">{userId === null ? 'Sign in to upload a video' : 'Drop a video here'}</p>
            <p className="muted">
              {limits && userId !== null
                ? `${limits.allowed_extensions.map((e) => e.slice(1).toUpperCase()).join(', ')}, up to ${formatSize(limits.max_size_bytes)} and ${describeLength(limits.max_duration_seconds)}.`
                : 'Your videos are private to your account.'}
            </p>
            <button type="button" className="button" disabled={!ready} onClick={() => input.current?.click()}>
              Choose video
            </button>
          </>
        )}
        <input
          ref={input}
          type="file"
          hidden
          data-testid="file-input"
          accept={Object.keys(MIME_BY_EXTENSION).join(',')}
          onChange={(event) => {
            void start(event.target.files);
            event.target.value = ''; // so the same file can be chosen again
          }}
        />
      </div>
      {state.status === 'anonymous' && (
        <p className="muted">
          <Link to="/register">Create an account</Link> to upload videos.
        </p>
      )}
    </section>
  );
}
