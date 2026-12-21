import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { ApiError } from '../api/client';
import { ANALYSIS_STAGES, MEDIA_STAGES, overallStatus } from '../api/labels';
import { deleteVideo, listJobs, retryAnalysis, retryJob, type Job, type JobList } from '../api/videos';
import { useAuth } from '../auth/AuthContext';
import { readToken } from '../auth/tokenStorage';
import { formatDuration, formatSize } from '../format';
import { Alert } from './Alert';

const PAGE = 5;
const MAX = 100; // the most the API returns in one request
const REFRESH_MS = 3_000;

function StatusBadge({ job }: { job: Job }) {
  const { tone, label } = overallStatus(job);
  return <span className={`badge badge-${tone}`}>{label}</span>;
}

export function RecentSummaries({ refreshKey }: { refreshKey: number }) {
  const { state, expireSession } = useAuth();
  const userId = state.status === 'authenticated' ? state.user.id : null;
  const [data, setData] = useState<{ userId: number; list: JobList }>();
  const [error, setError] = useState<string>();
  const [limit, setLimit] = useState(PAGE);
  const [version, setVersion] = useState(0); // bumped to reload
  const [confirmDelete, setConfirmDelete] = useState<string>();

  // Never show one account's list to another.
  const list = data && data.userId === userId ? data.list : undefined;
  const unfinished = list?.items.some(
    (job) =>
      job.status === 'queued' ||
      job.status === 'processing' ||
      job.analysis?.status === 'queued' ||
      job.analysis?.status === 'processing',
  );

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

  async function retryAi(jobId: string) {
    const token = readToken();
    if (!token) return;
    try {
      await retryAnalysis(token, jobId);
      setVersion((value) => value + 1);
    } catch (caught) {
      report(caught);
    }
  }

  async function remove(videoId: string) {
    const token = readToken();
    if (!token) return;
    try {
      await deleteVideo(token, videoId);
      setConfirmDelete(undefined);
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
                  <Link className="job-name" to={`/videos/${job.id}`}>
                    {job.video.original_filename}
                  </Link>
                  <StatusBadge job={job} />
                </div>
                <p className="job-meta">
                  {formatDuration(job.video.duration_seconds)} long, {formatSize(job.video.size_bytes)}, added{' '}
                  {new Date(job.created_at).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })}
                </p>
                {job.status === 'processing' && (
                  <p className="job-meta">{MEDIA_STAGES[job.stage ?? ''] ?? 'Starting'}…</p>
                )}
                {job.status === 'completed' && !job.analysis && (
                  <p className="job-meta">Frames and scenes are ready. Transcript and summary are not available yet.</p>
                )}
                {job.status === 'completed' && job.analysis?.status === 'queued' && (
                  <p className="job-meta">Frames and scenes are ready. AI analysis is waiting to start.</p>
                )}
                {job.status === 'completed' && job.analysis?.status === 'processing' && (
                  <p className="job-meta">AI analysis: {ANALYSIS_STAGES[job.analysis.stage ?? ''] ?? 'Starting'}…</p>
                )}
                {job.status === 'completed' && job.analysis?.status === 'completed' && (
                  <p className="job-meta">
                    The analysis is finished.{' '}
                    <Link to={`/videos/${job.id}`}>Open results</Link>
                  </p>
                )}
                {job.status === 'completed' && job.analysis?.status === 'failed' && (
                  <p className="job-error">
                    AI analysis failed: {job.analysis.error_message ?? 'unknown error'}{' '}
                    <button type="button" className="link-button" onClick={() => void retryAi(job.id)}>
                      Retry analysis
                    </button>
                  </p>
                )}
                {job.status === 'failed' && (
                  <p className="job-error">
                    {job.error_message ?? 'Processing failed.'}{' '}
                    <button type="button" className="link-button" onClick={() => void retry(job.id)}>
                      Retry
                    </button>
                  </p>
                )}
                <p className="job-actions">
                  {confirmDelete === job.id ? (
                    <>
                      Delete this video and all its files?{' '}
                      <button type="button" className="link-button job-delete" onClick={() => void remove(job.video.id)}>
                        Yes, delete
                      </button>{' '}
                      <button type="button" className="link-button" onClick={() => setConfirmDelete(undefined)}>
                        Cancel
                      </button>
                    </>
                  ) : (
                    <button type="button" className="link-button" onClick={() => setConfirmDelete(job.id)}>
                      Delete
                    </button>
                  )}
                </p>
              </li>
            ))}
          </ul>
          {!list.worker_running && unfinished && (
            <Alert tone="info">
              The processing worker is not running, so videos are waiting. They will continue when it is back.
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
