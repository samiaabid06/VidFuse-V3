import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { ApiError } from '../api/client';
import { listJobs, retryJob, type JobList, type JobStatus } from '../api/videos';
import { useAuth } from '../auth/AuthContext';
import { readToken } from '../auth/tokenStorage';
import { formatDuration, formatSize } from '../format';
import { Alert } from './Alert';

const LABELS: Record<JobStatus, string> = {
  queued: 'Queued',
  processing: 'Processing',
  completed: 'Completed',
  failed: 'Failed',
};
const STAGES: Record<string, string> = {
  probe: 'Reading video details',
  frames: 'Extracting frames',
  scenes: 'Detecting scenes',
  saving: 'Saving results',
};
const PAGE = 5;
const MAX = 100; // the most the API returns in one request
const REFRESH_MS = 3_000;

export function RecentSummaries({ refreshKey }: { refreshKey: number }) {
  const { state, expireSession } = useAuth();
  const userId = state.status === 'authenticated' ? state.user.id : null;
  const [data, setData] = useState<{ userId: number; list: JobList }>();
  const [error, setError] = useState<string>();
  const [limit, setLimit] = useState(PAGE);
  const [version, setVersion] = useState(0); // bumped to reload

  // Never show one account's list to another.
  const list = data && data.userId === userId ? data.list : undefined;
  const unfinished = list?.items.some((job) => job.status === 'queued' || job.status === 'processing');

  function report(caught: unknown) {
    if (caught instanceof ApiError && caught.status === 401) expireSession();
    else setError((caught as Error).message);
  }

  useEffect(() => {
    const token = readToken();
    if (userId === null || !token) return;
    let current = true; // ignore answers that arrive after a newer request
    listJobs(token, limit).then(
      (result) => {
        if (!current) return;
        setData({ userId, list: result });
        setError(undefined);
      },
      (caught) => current && report(caught),
    );
    return () => {
      current = false;
    };
  }, [userId, limit, version, refreshKey]);

  useEffect(() => {
    if (!unfinished) return;
    const timer = window.setInterval(() => {
      if (!document.hidden) setVersion((value) => value + 1);
    }, REFRESH_MS);
    return () => window.clearInterval(timer);
  }, [unfinished]);

  async function retry(jobId: string) {
    const token = readToken();
    if (!token) return;
    try {
      await retryJob(token, jobId);
      setVersion((value) => value + 1);
    } catch (caught) {
      report(caught);
    }
  }

  const signedIn = userId !== null;

  return (
    <section className="recent" aria-labelledby="recent-title">
      <h2 id="recent-title">{signedIn ? 'Recent uploads' : 'Recent summaries'}</h2>
      {signedIn && error && (
        <Alert tone="error">
          {error}{' '}
          <button type="button" className="link-button" onClick={() => setVersion((value) => value + 1)}>
            Try again
          </button>
        </Alert>
      )}
      {list && list.items.length > 0 ? (
        <>
          <ul className="jobs">
            {list.items.map((job) => (
              <li key={job.id}>
                <div className="job-head">
                  <span className="job-name">{job.video.original_filename}</span>
                  <span className={`badge badge-${job.status}`}>{LABELS[job.status]}</span>
                </div>
                <p className="job-meta">
                  {formatDuration(job.video.duration_seconds)} long, {formatSize(job.video.size_bytes)}, added{' '}
                  {new Date(job.created_at).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })}
                </p>
                {job.status === 'processing' && (
                  <p className="job-meta">{STAGES[job.stage ?? ''] ?? 'Starting'}…</p>
                )}
                {job.status === 'completed' && (
                  <p className="job-meta">Frames and scenes are ready. Transcript and summary are not available yet.</p>
                )}
                {job.status === 'failed' && (
                  <p className="job-error">
                    {job.error_message ?? 'Processing failed.'}{' '}
                    <button type="button" className="link-button" onClick={() => void retry(job.id)}>
                      Retry
                    </button>
                  </p>
                )}
              </li>
            ))}
          </ul>
          {!list.worker_running && unfinished && (
            <Alert tone="info">
              The processing worker is not running, so videos are waiting. Check the backend terminal.
            </Alert>
          )}
          {list.total > list.items.length && limit < MAX && (
            <button
              type="button"
              className="button button-quiet"
              onClick={() => setLimit((value) => Math.min(value + PAGE, MAX))}
            >
              Show more ({list.total - list.items.length} older)
            </button>
          )}
        </>
      ) : (
        !(signedIn && error && !list) && (
          <div className="empty">
            <div className="empty-frames" aria-hidden="true">
              <i />
              <i />
              <i />
            </div>
            <p className="empty-title">
              {!signedIn ? 'Sign in to see your summaries' : list ? 'No uploads yet' : 'Loading your uploads…'}
            </p>
            <p className="muted">
              {signedIn
                ? 'Videos you upload will be listed here with their status.'
                : 'Your summaries will be kept with your account.'}
            </p>
            {state.status === 'anonymous' && (
              <Link to="/login" className="button button-quiet">
                Sign in
              </Link>
            )}
          </div>
        )
      )}
    </section>
  );
}
