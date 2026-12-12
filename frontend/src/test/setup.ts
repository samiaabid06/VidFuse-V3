import { cleanup } from '@testing-library/react';
import { afterEach, vi } from 'vitest';
import { clearToken } from '../auth/tokenStorage';

window.scrollTo = () => {}; // not implemented in jsdom

afterEach(() => {
  cleanup();
  clearToken();
  vi.unstubAllGlobals();
});
