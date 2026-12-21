import { useCallback, useEffect, useRef, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { ApiError } from '../api/client';
import { ANALYSIS_STAGES, MEDIA_STAGES, STATUS_LABELS } from '../api/labels';
import {
  assetUrl,
  deleteVideo,
  getAccessToken,
  getAnalysis,
  getCapabilities,
  getJob,
  getMedia,
  getTranscript,
  retryAnalysis,
  retryJob,
  type AnalysisResult,
  type Capabilities,
  type Job,
  type MediaInfo,
  type Transcript,
} from '../api/videos';
import { useAuth } from '../auth/AuthContext';
import { readToken } from '../auth/tokenStorage';
import { Alert } from '../components/Alert';
import { SecureVideo } from '../components/SecureVideo';
import { formatDuration, formatSize } from '../format';

const REFRESH_MS = 3_000;
const SCORING_LABELS = { model: 'Trained model', heuristic: 'Unsupervised heuristic' } as const;

const clock = (seconds: number) => formatDuration(seconds);

export function VideoPage() {
  const { jobId = '' } = useParams();
  const navigate = useNavigate();
  const { expireSession } = useAuth();
  const [job, setJob] = useState<Job>();
  const [media, setMedia] = useState<MediaInfo>();
  const [analysis, setAnalysis] = useState<AnalysisResult>();
  const [transcript, setTranscript] = useState<Transcript>();
  const [caps, setCaps] = useState<Capabilities>();
  const [link, setLink] = useState<string>();
  const [error, setError] = useState<string>();
  const [notFound, setNotFound] = useState(false);
  const [version, setVersion] = useState(0);
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState(false);
  const original = useRef<HTMLVideoElement>(null);

  const report = useCallback(
    (caught: unknown) => {
      if (caught instanceof ApiError && caught.status === 401) expireSession();
      else if (caught instanceof ApiError && caught.status === 404) setNotFound(true);
      else setError((caught as Error).message);
    },
    [expireSession],
  );
  const reload = () => setVersion((value) => value + 1);

  const videoId = job?.video.id;
  const mediaDone = job?.status === 'completed';
  const analysisStatus = job?.analysis?.status;
  const analysisDone = analysisStatus === 'completed';
  const unfinished =
    job?.status === 'queued' ||
    job?.status === 'processing' ||
    analysisStatus === 'queued' ||
    analysisStatus === 'processing';

  // The job and everything that depends on its state.
  useEffect(() => {
    const token = readToken();
    if (!token) return;
    let current = true;
    (async () => {
      try {
        const loaded = await getJob(token, jobId);
        if (!current) return;
        setJob(loaded);
        setError(undefined);
        if (loaded.status === 'completed') {
          const [info, ai] = await Promise.all([
            getMedia(token, jobId),
            loaded.analysis ? getAnalysis(token, jobId) : Promise.resolve(undefined),
          ]);
          if (!current) return;
          setMedia(info);
          setAnalysis(ai);
          if (ai?.status === 'completed') {
            const spoken = await getTranscript(token, jobId);
            if (current) setTranscript(spoken);
          } else {
            setTranscript(undefined);
          }
        }
      } catch (caught) {
        if (current) report(caught);
      }
    })();
    return () => {
      current = false;
    };
  }, [jobId, version, report]);

  useEffect(() => {
    if (!unfinished) return;
    const timer = window.setInterval(() => !document.hidden && reload(), REFRESH_MS);
    return () => window.clearInterval(timer);
  }, [unfinished]);

  // Explains why an analysis is waiting (for example, the AI libraries are not installed).
  useEffect(() => {
    const token = readToken();
    if (!token || analysisStatus !== 'queued') return;
    getCapabilities(token).then(setCaps, () => undefined);
  }, [analysisStatus]);

  // A short-lived link token for playback and downloads, renewed before it expires.
  useEffect(() => {
    const token = readToken();
    if (!token || !videoId) return;
    let current = true;
    let timer: number | undefined;
    const renew = () =>
      getAccessToken(token, videoId).then(
        (issued) => {
          if (!current) return;
          setLink(issued.token);
          timer = window.setTimeout(renew, Math.max(issued.expires_in * 800, 5_000));
        },
        (caught) => current && report(caught),
      );
    void renew();
    return () => {
      current = false;
      window.clearTimeout(timer);
    };
  }, [videoId, report]);

  async function act(task: (token: string) => Promise<unknown>, after?: () => void) {
    const token = readToken();
    if (!token) return;
    setBusy(true);
    try {
      await task(token);
      after ? after() : reload();
    } catch (caught) {
      report(caught);
    } finally {
      setBusy(false);
    }
  }

  const seek = (seconds: number) => {
    const player = original.current;
    if (!player) return;
    player.currentTime = seconds;
    void player.play().catch(() => undefined);
    player.scrollIntoView?.({ behavior: 'smooth', block: 'center' });
  };

  if (notFound) {
    return (
      <div className="centered">
        <h1>Video not found</h1>
        <p className="muted">It may have been deleted, or it belongs to another account.</p>
        <Link to="/" className="button">
          Back to the dashboard
        </Link>
      </div>
    );
  }
  if (!job) {
    return error ? (
      <div className="centered">
        <Alert tone="error">
          {error}{' '}
          <button type="button" className="link-button" onClick={reload}>
            Try again
          </button>
        </Alert>
        <Link to="/">Back to the dashboard</Link>
      </div>
    ) : (
      <p className="muted video-loading" role="status">
        Loading this video…
      </p>
    );
  }

  const url = (path: Parameters<typeof assetUrl>[1]) => (link ? assetUrl(job.video.id, path, link) : undefined);
  const aiState = job.analysis;

  return (
    <article className="video-page">
      <Link to="/" className="back-link">
        ← Back to the dashboard
      </Link>
      <header className="video-head">
        <h1>{job.video.original_filename}</h1>
        <div className="video-badges">
          <span className={`badge badge-${job.status}`}>Processing: {STATUS_LABELS[job.status]}</span>
          {aiState && <span className={`badge badge-${aiState.status}`}>AI analysis: {STATUS_LABELS[aiState.status]}</span>}
        </div>
      </header>
      {error && <Alert tone="error">{error}</Alert>}

      <div className="video-grid">
        <div className="video-main">
          <section className="card player-card" aria-label="Original video player">
            <SecureVideo src={url('stream')} label="Original video" videoRef={original} />
          </section>

          {job.status === 'queued' && <Alert tone="info">Waiting to be processed.</Alert>}
          {job.status === 'processing' && (
            <Alert tone="info">{MEDIA_STAGES[job.stage ?? ''] ?? 'Starting'}…</Alert>
          )}
          {job.status === 'failed' && (
            <Alert tone="error">
              {job.error_message ?? 'Processing failed.'}{' '}
              <button type="button" className="link-button" disabled={busy} onClick={() => void act((t) => retryJob(t, job.id))}>
                Retry
              </button>
            </Alert>
          )}

          {mediaDone && !aiState && (
            <Alert tone="info">Frames and scenes are ready. AI analysis is turned off on this server.</Alert>
          )}
          {aiState?.status === 'queued' && (
            <Alert tone="info">
              AI analysis is waiting to start.
              {caps && !caps.libraries_installed && (
                <> The AI libraries are not installed on this server (missing: {caps.missing_libraries.join(', ')}). Your administrator can install them.</>
              )}
            </Alert>
          )}
          {aiState?.status === 'processing' && (
            <Alert tone="info">{ANALYSIS_STAGES[aiState.stage ?? ''] ?? 'Starting the analysis'}…</Alert>
          )}
          {aiState?.status === 'failed' && (
            <Alert tone="error">
              {aiState.error_message ?? 'The AI analysis failed.'}{' '}
              <button type="button" className="link-button" disabled={busy} onClick={() => void act((t) => retryAnalysis(t, job.id))}>
                Retry analysis
              </button>
            </Alert>
          )}

          {analysisDone && analysis && (
            <>
              {analysis.warnings.map((warning) => (
                <Alert key={warning} tone="info">
                  {warning}
                </Alert>
              ))}

              <section className="card" aria-labelledby="summary-title">
                <h2 id="summary-title">Summary</h2>
                {analysis.summary_text ? (
                  <>
                    <p className="summary-text">{analysis.summary_text}</p>
                    <p className="muted small">
                      Extractive: these sentences are taken from the transcript, not newly written.
                    </p>
                  </>
                ) : (
                  <p className="muted">{analysis.summary_note ?? 'No text summary is available for this video.'}</p>
                )}
              </section>

              <section className="card" aria-labelledby="moments-title">
                <h2 id="moments-title">Important moments</h2>
                {analysis.scoring_method && (
                  <p className="muted small">
                    Scoring: <strong>{SCORING_LABELS[analysis.scoring_method]}</strong>. {analysis.scoring_note}
                  </p>
                )}
                <ol className="moments">
                  {analysis.moments.map((moment) => (
                    <li key={moment.index}>
                      {moment.has_keyframe && (
                        <img
                          className="keyframe"
                          src={url(`keyframes/${moment.index}`)}
                          alt={`Frame from ${clock(moment.start)}`}
                          loading="lazy"
                        />
                      )}
                      <div>
                        <button type="button" className="link-button" onClick={() => seek(moment.start)}>
                          {clock(moment.start)} – {clock(moment.end)}
                        </button>
                        <span className="muted small"> · score {moment.score.toFixed(2)}</span>
                        <ul className="reasons">
                          {moment.reasons.map((reason) => (
                            <li key={reason.signal}>{reason.label}</li>
                          ))}
                        </ul>
                      </div>
                    </li>
                  ))}
                </ol>
              </section>

              <section className="card" aria-labelledby="transcript-title">
                <h2 id="transcript-title">Transcript</h2>
                {transcript && transcript.segments.length > 0 ? (
                  <details>
                    <summary>
                      Show {transcript.segments.length} lines
                      {transcript.language ? ` (language: ${transcript.language})` : ''}
                    </summary>
                    <ol className="transcript">
                      {transcript.segments.map((segment, i) => (
                        <li key={i}>
                          <button type="button" className="link-button" onClick={() => seek(segment.start)}>
                            {clock(segment.start)}
                          </button>{' '}
                          {segment.text}
                        </li>
                      ))}
                    </ol>
                  </details>
                ) : (
                  <p className="muted">
                    {analysis.transcript_status === 'no_audio' && 'This video has no audio track.'}
                    {analysis.transcript_status === 'no_speech' && 'No speech was detected in this video.'}
                    {analysis.transcript_status === 'failed' && 'Speech recognition failed, so there is no transcript.'}
                  </p>
                )}
              </section>
            </>
          )}
        </div>

        <aside className="video-side">
          {analysisDone && analysis?.has_highlight && (
            <section className="card highlight-card" aria-labelledby="highlight-title">
              <h2 id="highlight-title">Highlight video</h2>
              <SecureVideo src={url('highlight')} label="Highlight video player" />
              {analysis.highlight_duration_seconds != null && (
                <p className="muted small">{clock(analysis.highlight_duration_seconds)} long</p>
              )}
            </section>
          )}

          {link && mediaDone && (
            <section className="card" aria-labelledby="downloads-title">
              <h2 id="downloads-title">Downloads</h2>
              <ul className="downloads">
                {analysisDone && analysis?.has_highlight && (
                  <li><a href={url('download/highlight')} download>Highlight video (.mp4)</a></li>
                )}
                {analysisDone && analysis?.transcript_status === 'ok' && (
                  <li><a href={url('download/transcript')} download>Transcript (.txt)</a></li>
                )}
                {analysisDone && (
                  <li><a href={url('download/summary')} download>Summary and moments (.txt)</a></li>
                )}
                <li><a href={url('download/original')} download>Original video</a></li>
              </ul>
            </section>
          )}

          {media && (
            <section className="card" aria-labelledby="details-title">
              <h2 id="details-title">Video details</h2>
              <dl className="details">
                <div><dt>Duration</dt><dd>{clock(media.duration_seconds)}</dd></div>
                <div><dt>Resolution</dt><dd>{media.width} × {media.height}</dd></div>
                <div><dt>File size</dt><dd>{formatSize(job.video.size_bytes)}</dd></div>
                <div><dt>Frames</dt><dd>{media.frame_count.toLocaleString()}</dd></div>
                <div><dt>Scenes</dt><dd>{media.scene_count}</dd></div>
                <div><dt>Audio</dt><dd>{media.has_audio ? media.audio_codec : 'None'}</dd></div>
              </dl>
            </section>
          )}

          <section className="card danger-zone" aria-labelledby="delete-title">
            <h2 id="delete-title">Delete</h2>
            {confirming ? (
              <>
                <p>
                  Delete this video, its summary, transcript, highlight and every stored file? This cannot be undone.
                </p>
                <div className="actions">
                  <button
                    type="button"
                    className="button button-danger"
                    disabled={busy}
                    onClick={() => void act((t) => deleteVideo(t, job.video.id), () => navigate('/'))}
                  >
                    Delete permanently
                  </button>
                  <button type="button" className="button button-quiet" onClick={() => setConfirming(false)}>
                    Cancel
                  </button>
                </div>
              </>
            ) : (
              <button type="button" className="button button-quiet" onClick={() => setConfirming(true)}>
                Delete video…
              </button>
            )}
          </section>
        </aside>
      </div>
    </article>
  );
}
