import type { Job, JobStatus } from './videos';

export const STATUS_LABELS: Record<JobStatus, string> = {
  queued: 'Queued',
  processing: 'Processing',
  completed: 'Completed',
  failed: 'Failed',
};

/**
 * One status for a video in the list. Media processing finishes before the AI analysis does, so
 * "Completed" is shown only when both are done.
 */
export function overallStatus(job: Job): { tone: JobStatus; label: string } {
  const analysis = job.status === 'completed' ? job.analysis?.status : undefined;
  if (analysis === 'queued' || analysis === 'processing') return { tone: 'processing', label: 'Analysing' };
  if (analysis === 'failed') return { tone: 'failed', label: 'Analysis failed' };
  return { tone: job.status, label: STATUS_LABELS[job.status] };
}

export const MEDIA_STAGES: Record<string, string> = {
  probe: 'Reading video details',
  frames: 'Extracting frames',
  scenes: 'Detecting scenes',
  saving: 'Saving results',
};

export const ANALYSIS_STAGES: Record<string, string> = {
  loading: 'Preparing the AI models',
  visual: 'Analysing the frames',
  audio: 'Extracting the audio',
  transcribe: 'Transcribing speech',
  text: 'Reading the transcript',
  scoring: 'Scoring every moment',
  selection: 'Choosing the important moments',
  summary: 'Preparing the summary',
  highlight: 'Rendering the highlight video',
  saving: 'Saving results',
};
