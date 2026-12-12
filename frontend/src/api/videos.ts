import { ApiError, BASE_URL, UNREACHABLE, describe, request } from './client';
import { ENDPOINTS } from './contract';

export type JobStatus = 'queued' | 'processing' | 'completed' | 'failed';

export interface Job {
  id: string;
  status: JobStatus;
  stage: string | null;
  error_message: string | null;
  created_at: string;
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
