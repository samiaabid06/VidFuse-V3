import { PASSWORD_MAX_LENGTH, PASSWORD_MIN_LENGTH } from '../api/contract';

export function nameError(value: string): string | undefined {
  if (!value.trim()) return 'Enter your name.';
  if (value.trim().length > 100) return 'Name must be 100 characters or fewer.';
}

export function emailError(value: string): string | undefined {
  if (!value.trim()) return 'Enter your email address.';
  if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(value.trim())) {
    return 'Enter an email like name@example.com.';
  }
}

export function newPasswordError(value: string): string | undefined {
  if (value.length < PASSWORD_MIN_LENGTH) {
    return `Use at least ${PASSWORD_MIN_LENGTH} characters.`;
  }
  if (value.length > PASSWORD_MAX_LENGTH) {
    return `Use ${PASSWORD_MAX_LENGTH} characters or fewer.`;
  }
  if (!/[A-Za-z]/.test(value)) return 'Password must contain at least one letter.';
  if (!/[0-9]/.test(value)) return 'Password must contain at least one number.';
}
