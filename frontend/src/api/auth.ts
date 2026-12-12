import { request } from './client';
import {
  ENDPOINTS,
  LOGIN_ENCODING,
  type Credentials,
  type RegistrationData,
  type TokenResponse,
  type User,
} from './contract';

const JSON_HEADERS = { 'Content-Type': 'application/json' };

export function register(data: RegistrationData): Promise<User> {
  return request<User>(ENDPOINTS.register, {
    method: 'POST',
    headers: JSON_HEADERS,
    body: JSON.stringify(data),
  });
}

export function login({ email, password }: Credentials): Promise<TokenResponse> {
  const init: RequestInit =
    LOGIN_ENCODING === 'form'
      ? { method: 'POST', body: new URLSearchParams({ username: email, password }) }
      : { method: 'POST', headers: JSON_HEADERS, body: JSON.stringify({ email, password }) };

  return request<TokenResponse>(ENDPOINTS.login, init);
}

export function fetchCurrentUser(token: string): Promise<User> {
  return request<User>(ENDPOINTS.me, {
    headers: { Authorization: `Bearer ${token}` },
  });
}
