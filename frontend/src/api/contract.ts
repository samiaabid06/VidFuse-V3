export const ENDPOINTS = {
  register: '/api/v1/auth/register',
  login: '/api/v1/auth/login',
  me: '/api/v1/auth/me',
  videos: '/api/v1/videos',
  uploadLimits: '/api/v1/videos/limits',
  jobs: '/api/v1/jobs',
  analysisCapabilities: '/api/v1/analysis/capabilities',
} as const;

export const LOGIN_ENCODING: 'json' | 'form' = 'json';

export interface Credentials {
  email: string;
  password: string;
}

export interface RegistrationData extends Credentials {
  name: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
}

export interface User {
  id: number;
  name: string;
  email: string;
  is_active: boolean;
  created_at: string;
}

export const PASSWORD_MIN_LENGTH = 8;
export const PASSWORD_MAX_LENGTH = 128;
