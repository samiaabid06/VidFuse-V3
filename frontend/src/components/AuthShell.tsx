import type { ReactNode } from 'react';
import { TrackTimeline } from './TrackTimeline';

export function AuthShell({ title, lead, children }: { title: string; lead: string; children: ReactNode }) {
  return (
    <div className="auth">
      <section className="auth-form">
        <h1>{title}</h1>
        <p className="lead">{lead}</p>
        {children}
      </section>
      <aside className="auth-aside">
        <TrackTimeline />
      </aside>
    </div>
  );
}
