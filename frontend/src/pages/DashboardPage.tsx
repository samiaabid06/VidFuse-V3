import { useState } from 'react';
import { Link } from 'react-router-dom';
import { useAuth } from '../auth/AuthContext';
import { Faq } from '../components/Faq';
import { HomeSections } from '../components/HomeSections';
import { RecentSummaries } from '../components/RecentSummaries';
import { TrackTimeline } from '../components/TrackTimeline';
import { UploadPanel } from '../components/UploadPanel';

export function DashboardPage() {
  const { state } = useAuth();
  // Changes after each upload so that the list reloads.
  const [uploads, setUploads] = useState(0);

  return (
    <>
      <section className="hero">
        <div className="hero-copy">
          <h1>Long videos, cut to the moments that matter</h1>
          <p className="lead">
            VidFuse analyses the picture, sound and speech of a video together, then gives you a short highlight video,
            the key moments, a transcript and a written summary.
          </p>
          <div className="actions">
            {state.status === 'anonymous' ? (
              <Link className="button" to="/register">
                Get started
              </Link>
            ) : (
              <a className="button" href="#summarize">
                Summarize a video
              </a>
            )}
            <Link className="button button-quiet" to="/#how-it-works">
              How it works
            </Link>
          </div>
        </div>
        <TrackTimeline />
      </section>
      <div className="workspace">
        <UploadPanel onUploaded={() => setUploads((count) => count + 1)} />
        <RecentSummaries refreshKey={uploads} />
      </div>
      <HomeSections />
      <Faq />
    </>
  );
}
