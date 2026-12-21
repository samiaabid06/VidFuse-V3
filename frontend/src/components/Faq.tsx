/** Every answer must match the implementation: check the backend before changing one. */
const QUESTIONS: [question: string, answer: string][] = [
  [
    'What is VidFuse?',
    'VidFuse is a video summarization and analysis platform. It studies the picture, sound and speech of a video together and returns a short highlight video, a list of key moments, a transcript and a written summary.',
  ],
  [
    'What types of videos can I upload?',
    'MP4, MOV, WebM and MKV files, one at a time. Videos with clear speech, such as talks, lessons and product demos, give the fullest results, because the transcript and written summary depend on what is said.',
  ],
  [
    'What is the maximum video length and file size?',
    'The standard limits are 15 minutes and 500 MB per video. The upload panel shows the limits that apply once you are signed in.',
  ],
  [
    'How does video summarization work?',
    'Speech is transcribed with timestamps and joined into sentences. VidFuse then picks the sentences that best represent the whole transcript and shows them in their original order. They are quoted, not rewritten, so any transcription mistake can also appear in the summary.',
  ],
  [
    'How are highlights selected?',
    'Each point in the video gets an importance score. When there is enough speech, VidFuse combines those scores with how informative each sentence is, and favours whole sentences from different parts of the video. Otherwise it picks the highest-scoring segments that fit the highlight length and avoids near-identical shots where it can.',
  ],
  [
    'Does VidFuse analyse both audio and visual content?',
    'Yes. It uses sampled frames, scene changes, sound features and transcribed speech. The trained scoring model learned from picture and sound only; what is said influences the highlight through a separate transcript step. Each result names the scoring method that was used.',
  ],
  [
    'Can I download the generated highlight?',
    'Yes. A finished analysis offers the highlight as an MP4 and the summary with its key moments as a text file. The transcript is available as text when speech was found, and you can download the original video too.',
  ],
  [
    'How long does processing take?',
    'It depends on the length and resolution of the video, the hardware VidFuse runs on, and whether other videos are ahead in the queue. The current stage is shown while you wait. Once the upload has finished you can leave the page and come back later.',
  ],
  [
    'Do I need an account?',
    'Yes. Uploading requires an account with a name, email address and password. Your videos and results are visible only when you are signed in to it, and deleting a video removes its results too.',
  ],
];

export function Faq() {
  return (
    <section id="faq" className="home-section split" aria-labelledby="faq-title">
      <div>
        <h2 id="faq-title">Frequently asked questions</h2>
        <p className="muted">What VidFuse accepts, how it chooses, and what you can keep.</p>
      </div>
      <div className="faq-list">
        {QUESTIONS.map(([question, answer]) => (
          // The shared name makes the browser close the open answer when another is opened.
          <details key={question} name="faq">
            <summary>{question}</summary>
            <p>{answer}</p>
          </details>
        ))}
      </div>
    </section>
  );
}
