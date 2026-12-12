/**
 * The access token is kept in sessionStorage: it survives a reload and is dropped when the tab closes.
 * It is still readable by any script on the page, so it is not as safe as an httpOnly cookie.
 */
const KEY = 'vidfuse.access_token';
let memoryToken: string | null = null; // used when the browser blocks storage

export function readToken(): string | null {
  try {
    return window.sessionStorage.getItem(KEY) ?? memoryToken;
  } catch {
    return memoryToken;
  }
}

export function writeToken(token: string): void {
  memoryToken = token;
  try {
    window.sessionStorage.setItem(KEY, token);
  } catch {
    /* memory fallback already set */
  }
}

export function clearToken(): void {
  memoryToken = null;
  try {
    window.sessionStorage.removeItem(KEY);
  } catch {
    /* nothing stored */
  }
}
