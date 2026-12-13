import type { JobStatus } from './videos';

export const STATUS_LABELS: Record<JobStatus, string> = {
  queued: 'Queued',
  processing: 'Processing',
  completed: 'Completed',
  failed: 'Failed',
};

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
