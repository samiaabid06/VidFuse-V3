import { startTransition, useEffect } from 'react';
import { Link, NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom';
import { useAuth } from '../auth/AuthContext';
import { Logo } from './Logo';

const TITLES: Record<string, string> = {
  '/': 'Dashboard',
  '/login': 'Sign in',
  '/register': 'Create account',
  '/profile': 'Profile',
};

export function Layout() {
  const { state, signOut } = useAuth();
  const { pathname } = useLocation();
  const navigate = useNavigate();

  useEffect(() => {
    const title = pathname.startsWith('/videos/') ? 'Video' : (TITLES[pathname] ?? 'Page not found');
    document.title = `${title} | VidFuse-V3`;
    window.scrollTo?.(0, 0);
  }, [pathname]);

  const logOut = () => {
    // Router updates are transitions; batch the sign-out with them so a private page
    // does not redirect to sign-in before the dashboard loads.
    startTransition(() => {
      navigate('/');
      signOut();
    });
  };

  return (
    <>
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <header className="topbar">
        <div className="container topbar-inner">
          <Logo />
          <nav aria-label="Main">
            <NavLink to="/" end>
              Dashboard
            </NavLink>
            <NavLink to="/profile">Profile</NavLink>
          </nav>
          <div className="account">
            {state.status === 'anonymous' && (
              <>
                <Link to="/login" className="text-link">
                  Sign in
                </Link>
                <Link to="/register" className="button button-small">
                  Create account
                </Link>
              </>
            )}
            {(state.status === 'authenticated' || state.status === 'unavailable') && (
              <button type="button" className="button button-small button-quiet" onClick={logOut}>
                Log out
              </button>
            )}
            {state.status === 'loading' && <span className="muted">Checking session…</span>}
          </div>
        </div>
      </header>
      <main id="main" className="container">
        <Outlet />
      </main>
      <footer className="container footer">VidFuse-V3, a final-year B.Tech CSE research project.</footer>
    </>
  );
}
