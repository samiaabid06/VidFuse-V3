import { useEffect, useRef, type RefObject } from 'react';

/**
 * A video player for a link that carries a short-lived token. When the token is renewed the
 * address changes; the player then resumes at the same time instead of starting over.
 */
export function SecureVideo({
  src,
  label,
  videoRef,
}: {
  src: string | undefined;
  label: string;
  videoRef?: RefObject<HTMLVideoElement | null>;
}) {
  const own = useRef<HTMLVideoElement>(null);
  const ref = videoRef ?? own;
  const resume = useRef<{ time: number; playing: boolean }>({ time: 0, playing: false });

  useEffect(() => {
    const video = ref.current;
    if (!video) return;
    const remember = () => {
      resume.current = { time: video.currentTime, playing: !video.paused && !video.ended };
    };
    const restore = () => {
      const { time, playing } = resume.current;
      if (time > 0) video.currentTime = time;
      if (playing) void video.play().catch(() => undefined);
    };
    video.addEventListener('timeupdate', remember);
    video.addEventListener('pause', remember);
    video.addEventListener('loadedmetadata', restore);
    return () => {
      video.removeEventListener('timeupdate', remember);
      video.removeEventListener('pause', remember);
      video.removeEventListener('loadedmetadata', restore);
    };
  }, [ref]);

  if (!src) return <div className="player player-wait">Loading the player…</div>;
  return (
    <video ref={ref} className="player" src={src} controls preload="metadata" aria-label={label}>
      Your browser cannot play this video.
    </video>
  );
}
