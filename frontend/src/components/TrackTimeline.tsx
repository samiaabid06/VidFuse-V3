/** An illustration of the planned pipeline. It does not show data from any real video. */

// Highlighted ranges as [start %, width %], shared by all three tracks to show temporal alignment.
const HIGHLIGHTS: [number, number][] = [
  [11, 14],
  [44, 19],
  [78, 11],
];
const FRAMES = Array.from({ length: 12 }, (_, i) => i);
const WAVE = Array.from({ length: 64 }, (_, i) => 18 + Math.abs(Math.sin(i * 0.7) * Math.cos(i * 0.23)) * 82);
const WORDS = [7, 11, 5, 9, 6, 12, 8, 5, 10, 7];

export function TrackTimeline() {
  return (
    <figure className="timeline">
      <div
        className="timeline-stage"
        role="img"
        aria-label="Illustration: video frames, audio and transcript lined up in time, with the same moments highlighted in all three."
      >
        <span className="track-name">Frames</span>
        <div className="track frames">
          {FRAMES.map((i) => (
            <i key={i} className={`frame frame-${i % 4}`} />
          ))}
        </div>
        <span className="track-name">Audio</span>
        <div className="track wave">
          {WAVE.map((height, i) => (
            <i key={i} style={{ height: `${height}%` }} />
          ))}
        </div>
        <span className="track-name">Text</span>
        <div className="track words">
          {WORDS.map((width, i) => (
            <i key={i} style={{ flexGrow: width }} />
          ))}
        </div>
        <div className="overlay">
          {HIGHLIGHTS.map(([left, width]) => (
            <b key={left} style={{ left: `${left}%`, width: `${width}%` }} />
          ))}
          <em className="playhead" />
        </div>
      </div>
      <figcaption>How it is designed to work: the moments that matter across all three tracks become the summary. Illustration only.</figcaption>
    </figure>
  );
}
