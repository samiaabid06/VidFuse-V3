import { Link } from 'react-router-dom';

export function Logo() {
  return (
    <Link to="/" className="logo" aria-label="VidFuse-V3 home">
      <img src="/favicon.svg" alt="" width="32" height="32" />
      <span>VidFuse-V3</span>
    </Link>
  );
}
