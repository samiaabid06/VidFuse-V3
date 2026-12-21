import { Link } from 'react-router-dom';

export function NotFoundPage() {
  return (
    <div className="centered">
      <h1>Page not found</h1>
      <p className="muted">That address doesn't match any page in VidFuse.</p>
      <Link to="/" className="button">
        Go to dashboard
      </Link>
    </div>
  );
}
