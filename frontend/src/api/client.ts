export const BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? '').trim().replace(/\/+$/, '');
const TIMEOUT_MS = 15_000;

export class ApiError extends Error {
  constructor(
    message: string,
    /** HTTP status, or 0 when the server could not be reached. */
    readonly status: number,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

export const UNREACHABLE = 'Could not reach the VidFuse server. Check that the backend is running, then try again.';

/** Turns FastAPI's `detail` (string or validation list) into a sentence, without echoing inputs. */
export function describe(body: unknown, status: number): string {
  if (status >= 500) return 'The server had a problem. Check the backend terminal, then try again.';
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    const messages = detail.map((item: { loc?: unknown[]; msg?: string }) => {
      const field = item.loc?.filter((part) => part !== 'body').join('.');
      return field ? `${field}: ${item.msg}` : item.msg;
    });
    if (messages.length) return messages.join('. ');
  }
  return `The request failed (HTTP ${status}).`;
}

export async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${BASE_URL}${path}`, {
      ...init,
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
  } catch {
    throw new ApiError(UNREACHABLE, 0);
  }

  if (response.status === 204) return undefined as T; // success with no body (for example DELETE)
  const body: unknown = await response.json().catch(() => null);
  if (!response.ok) throw new ApiError(describe(body, response.status), response.status);
  if (body === null) throw new ApiError('The server sent an unreadable response.', response.status);
  return body as T;
}
