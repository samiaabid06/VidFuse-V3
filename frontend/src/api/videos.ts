import { ApiError, BASE_URL, UNREACHABLE, describe, request } from './client';
import { ENDPOINTS } from './contract';

export type JobStatus = 'queued' | 'processing' | 'completed' | 'failed';

/** The AI analysis is tracked separately from the media job: a job can be completed while the analysis is not. */
export interface AnalysisState {
  status: JobStatus;
  stage: string | null;
  error_message: string | null;
  finished_at: string | null;
}

export interface Job {
  id: string;
  status: JobStatus;
  stage: string | null;
  error_message: string | null;
  created_at: string;
  /** Absent until media processing has finished. */
  analysis?: AnalysisState | null;
  video: {
    id: string;
    original_filename: string;
    size_bytes: number;
    duration_seconds: number;
  };
}

export interface JobList {
  items: Job[];
  total: number;
  /** False means queued videos are waiting because nothing is processing them. */
  worker_running: boolean;
}

export interface UploadLimits {
  max_size_bytes: number;
  max_duration_seconds: number;
  allowed_extensions: string[];
}

export interface MediaInfo {
  width: number;
  height: number;
  fps: number;
  frame_count: number;
  duration_seconds: number;
  video_codec: string;
  audio_codec: string | null;
  has_audio: boolean;
  sampled_frame_count: number;
  scene_count: number;
}

export interface Reason {
  signal: string;
  label: string;
  value: number;
}

export interface Moment {
  index: number;
  start: number;
  end: number;
  score: number;
  reasons: Reason[];
  has_keyframe: boolean;
}

export type TranscriptStatus = 'ok' | 'no_speech' | 'no_audio' | 'failed';

export interface AnalysisResult {
  status: JobStatus;
  stage: string | null;
  error_message: string | null;
  finished_at: string | null;
  scoring_method: 'model' | 'heuristic' | null;
  scoring_note: string | null;
  transcript_status: TranscriptStatus | null;
  transcript_language: string | null;
  summary_text: string | null;
  summary_note: string | null;
  moments: Moment[];
  has_highlight: boolean;
  highlight_duration_seconds: number | null;
  warnings: string[];
}

export interface Transcript {
  status: TranscriptStatus;
  language: string | null;
  segments: { start: number; end: number; text: string }[];
}

export interface Capabilities {
  enabled: boolean;
  libraries_installed: boolean;
  missing_libraries: string[];
  trained_checkpoint: boolean;
}

const bearer = (token: string) => ({ Authorization: `Bearer ${token}` });

export function fetchUploadLimits(token: string): Promise<UploadLimits> {
  return request<UploadLimits>(ENDPOINTS.uploadLimits, { headers: bearer(token) });
}

export function listJobs(token: string, limit: number): Promise<JobList> {
  return request<JobList>(`${ENDPOINTS.jobs}?limit=${limit}`, { headers: bearer(token) });
}

export function retryJob(token: string, jobId: string): Promise<Job> {
  return request<Job>(`${ENDPOINTS.jobs}/${encodeURIComponent(jobId)}/retry`, {
    method: 'POST',
    headers: bearer(token),
  });
}

/**
 * Sends the file as the request body. XMLHttpRequest is used because fetch cannot
 * report upload progress. `onProgress` receives the share of bytes actually sent.
 */
export function uploadVideo(
  token: string,
  file: File,
  contentType: string,
  onProgress: (fraction: number) => void,
  signal: AbortSignal,
): Promise<Job> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${BASE_URL}${ENDPOINTS.videos}`);
    xhr.setRequestHeader('Authorization', `Bearer ${token}`);
    xhr.setRequestHeader('Content-Type', contentType);
    xhr.setRequestHeader('X-Filename', encodeURIComponent(file.name));
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress(event.loaded / event.total);
    };
    xhr.onload = () => {
      let body: unknown = null;
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        /* handled below */
      }
      if (xhr.status === 201 && body) resolve(body as Job);
      else reject(new ApiError(describe(body, xhr.status), xhr.status));
    };
    xhr.onerror = () => reject(new ApiError(UNREACHABLE, 0));
    xhr.onabort = () => reject(new DOMException('Upload cancelled', 'AbortError'));
    signal.addEventListener('abort', () => xhr.abort());
    xhr.send(file);
  });
}

const jobUrl = (jobId: string) => `${ENDPOINTS.jobs}/${encodeURIComponent(jobId)}`;

export const getJob = (token: string, jobId: string) => request<Job>(jobUrl(jobId), { headers: bearer(token) });

export const getMedia = (token: string, jobId: string) =>
  request<MediaInfo>(`${jobUrl(jobId)}/media`, { headers: bearer(token) });

export const getAnalysis = (token: string, jobId: string) =>
  request<AnalysisResult>(`${jobUrl(jobId)}/analysis`, { headers: bearer(token) });

export const getTranscript = (token: string, jobId: string) =>
  request<Transcript>(`${jobUrl(jobId)}/analysis/transcript`, { headers: bearer(token) });

export const retryAnalysis = (token: string, jobId: string) =>
  request<Job>(`${jobUrl(jobId)}/analysis/retry`, { method: 'POST', headers: bearer(token) });

export const getCapabilities = (token: string) =>
  request<Capabilities>(ENDPOINTS.analysisCapabilities, { headers: bearer(token) });

export const deleteVideo = (token: string, videoId: string) =>
  request<void>(`${ENDPOINTS.videos}/${encodeURIComponent(videoId)}`, { method: 'DELETE', headers: bearer(token) });

export const getAccessToken = (token: string, videoId: string) =>
  request<{ token: string; expires_in: number }>(`${ENDPOINTS.videos}/${encodeURIComponent(videoId)}/access-token`, {
    method: 'POST',
    headers: bearer(token),
  });

export type AssetPath = 'stream' | 'highlight' | `keyframes/${number}` | `download/${'original' | 'transcript' | 'summary' | 'highlight'}`;

/** URL of one of a video's files. A <video> element cannot send headers, so a short-lived link token goes in the URL. */
export const assetUrl = (videoId: string, path: AssetPath, linkToken: string) =>
  `${BASE_URL}${ENDPOINTS.videos}/${encodeURIComponent(videoId)}/${path}?token=${encodeURIComponent(linkToken)}`;
