import { useState } from 'react';
import { RecentSummaries } from '../components/RecentSummaries';
import { TrackTimeline } from '../components/TrackTimeline';
import { UploadPanel } from '../components/UploadPanel';

export function DashboardPage() {
  // Changes after each upload so that the list reloads.
  const [uploads, setUploads] = useState(0);

  return (
    <>
      <section className="hero">
        <div className="hero-copy">
          <h1>Long videos, cut to the moments that matter</h1>
          <p className="lead">
            VidFuse-V3 reads a video's frames, sound and words together, then produces a transcript, a written
            summary, the important moments and a short highlight clip.
          </p>
          <a className="button" href="#summarize">
            Summarize a video
          </a>
        </div>
        <TrackTimeline />
      </section>
      <div className="workspace">
        <UploadPanel onUploaded={() => setUploads((count) => count + 1)} />
        <RecentSummaries refreshKey={uploads} />
      </div>
    </>
  );
}
