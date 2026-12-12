import { Navigate, Outlet, useLocation } from 'react-router-dom';
import { useAuth } from './AuthContext';

/** Keeps signed-out visitors off private pages. The backend still enforces access to data. */
export function ProtectedRoute() {
  const { state, retry } = useAuth();
  const { pathname } = useLocation();

  if (state.status === 'loading') {
    return (
      <p className="centered muted" role="status">
        Checking your session…
      </p>
    );
  }
  if (state.status === 'unavailable') {
    return (
      <div className="centered" role="alert">
        <p>{state.message}</p>
        <button type="button" className="button" onClick={retry}>
          Try again
        </button>
      </div>
    );
  }
  if (state.status === 'anonymous') return <Navigate to="/login" replace state={{ from: pathname }} />;
  return <Outlet />;
}
