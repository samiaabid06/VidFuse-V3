/** Explains the product on the homepage. Every statement here must match what the backend does. */

const STEPS = [
  {
    title: 'Upload a video',
    text: 'Choose or drop an MP4, MOV, WebM or MKV file. Its type, size and length are checked before it is accepted.',
  },
  {
    title: 'VidFuse analyses it',
    text: 'Frames, sound and speech are read in the background and placed on one timeline, so each moment can be scored. The current stage is shown while you wait.',
  },
  {
    title: 'Review the results',
    text: 'Watch the highlight, jump to any key moment in the original, read the summary, and download what you need.',
  },
];

const OUTPUTS = [
  ['Highlight video', 'The selected moments, cut from the original and joined into one MP4 you can play or download.'],
  ['Key moments', 'Each moment with its time range, a frame, its score and the signals behind it. Select one to play it.'],
  ['Transcript', 'What was said, line by line with timestamps, when the video contains speech.'],
  ['Written summary', 'Sentences quoted from the whole transcript, in their original order.'],
];

const SIGNALS = [
  ['Picture', 'Sampled frames and scene changes show what is on screen and when it changes.'],
  ['Sound', 'Loudness and sudden events mark energy that a silent frame cannot show.'],
  ['Speech', 'The transcript shows which sentences carry the most information, and where they begin and end.'],
];

export function HomeSections() {
  return (
    <>
      <section id="how-it-works" className="home-section" aria-labelledby="how-title">
        <h2 id="how-title">From upload to summary in three steps</h2>
        <ol className="steps">
          {STEPS.map(({ title, text }) => (
            <li key={title}>
              <h3>{title}</h3>
              <p>{text}</p>
            </li>
          ))}
        </ol>
      </section>

      <section className="home-section split" aria-labelledby="signals-title">
        <div>
          <h2 id="signals-title">Why picture, sound and speech together</h2>
          <p className="muted">
            Finding the useful minutes of a lecture, demo or recording usually means watching all of it. Frames alone
            miss what is said, and a transcript misses what is shown. VidFuse compares them at the same point in time.
          </p>
        </div>
        <dl className="rows">
          {SIGNALS.map(([term, text]) => (
            <div key={term}>
              <dt>{term}</dt>
              <dd>{text}</dd>
            </div>
          ))}
        </dl>
      </section>

      <section className="home-section split" aria-labelledby="outputs-title">
        <div>
          <h2 id="outputs-title">What you get for each video</h2>
          <p className="muted">
            Results stay with your account until you delete the video. If there is no speech, VidFuse says so and still
            returns the key moments and highlight.
          </p>
        </div>
        <dl className="rows">
          {OUTPUTS.map(([term, text]) => (
            <div key={term}>
              <dt>{term}</dt>
              <dd>{text}</dd>
            </div>
          ))}
        </dl>
      </section>
    </>
  );
}
