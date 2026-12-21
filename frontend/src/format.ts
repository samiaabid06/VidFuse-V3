export function formatSize(bytes: number): string {
  const mb = bytes / (1024 * 1024);
  if (mb >= 100 && Number.isInteger(mb)) return `${mb} MB`; // a limit such as 500 MB
  if (mb >= 1) return `${mb.toFixed(1)} MB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

export function formatDuration(seconds: number): string {
  const total = Math.round(seconds);
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`;
}
