import { jest } from '@jest/globals';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { ServerError } from '@/lib/request';

const authenticate = jest.fn<() => Promise<void>>();
jest.unstable_mockModule('../api/auth', () => ({ login: authenticate }));
jest.unstable_mockModule('next/navigation', () => ({ useRouter: () => ({ refresh: jest.fn(), replace: jest.fn() }) }));
const { Signin } = await import('./signin');
afterEach(() => { cleanup(); jest.clearAllMocks(); });

test.each([
  [429, 'Too many login attempts. Wait one minute before trying again.'],
  [503, 'Login is temporarily unavailable. Try again shortly.'],
  [400, 'Could not login with provided credentials.'],
] as const)('login status %i gives a fixed recovery message', async (status, message) => {
  const response = { status, headers: { get: () => null } } as unknown as Response;
  authenticate.mockRejectedValue(new ServerError(response, 'upstream detail'));
  render(<Signin />);
  fireEvent.submit(screen.getByRole('button', { name: 'Login' }).closest('form')!);
  const alert = await screen.findByRole('alert');
  expect(alert.textContent).toContain(message);
  expect(alert.textContent).not.toContain('upstream detail');
});
