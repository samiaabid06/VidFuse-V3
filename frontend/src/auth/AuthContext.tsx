import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react';
import * as api from '../api/auth';
import { ApiError } from '../api/client';
import type { Credentials, User } from '../api/contract';
import { clearToken, readToken, writeToken } from './tokenStorage';

export type AuthState =
  | { status: 'loading' }
  | { status: 'anonymous'; notice?: string }
  | { status: 'authenticated'; user: User }
  /** A token exists but the server could not confirm it. */
  | { status: 'unavailable'; message: string };

interface AuthContextValue {
  state: AuthState;
  signIn: (credentials: Credentials) => Promise<void>;
  signOut: () => void;
  /** Call when the server rejects the token. */
  expireSession: () => void;
  retry: () => void;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<AuthState>(() =>
    readToken() ? { status: 'loading' } : { status: 'anonymous' },
  );

  const restore = useCallback(async () => {
    const token = readToken();
    if (!token) return setState({ status: 'anonymous' });
    setState({ status: 'loading' });
    try {
      const user = await api.fetchCurrentUser(token);
      // Ignore the answer if the user signed out or in again while we waited.
      if (readToken() === token) setState({ status: 'authenticated', user });
    } catch (error) {
      if (readToken() !== token) return;
      if (error instanceof ApiError && (error.status === 401 || error.status === 403)) {
        clearToken();
        setState({ status: 'anonymous', notice: 'Your session ended. Sign in again.' });
      } else {
        setState({ status: 'unavailable', message: (error as Error).message });
      }
    }
  }, []);

  useEffect(() => {
    void restore();
  }, [restore]);

  const signIn = useCallback(async (credentials: Credentials) => {
    const { access_token } = await api.login(credentials);
    if (!access_token) throw new ApiError('The server did not return an access token.', 200);
    const user = await api.fetchCurrentUser(access_token);
    writeToken(access_token);
    setState({ status: 'authenticated', user });
  }, []);

  const signOut = useCallback(() => {
    clearToken();
    setState({ status: 'anonymous' });
  }, []);

  const expireSession = useCallback(() => {
    clearToken();
    setState({ status: 'anonymous', notice: 'Your session ended. Sign in again.' });
  }, []);

  const value = useMemo(
    () => ({ state, signIn, signOut, expireSession, retry: () => void restore() }),
    [state, signIn, signOut, expireSession, restore],
  );
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const value = useContext(AuthContext);
  if (!value) throw new Error('useAuth must be used inside AuthProvider');
  return value;
}
