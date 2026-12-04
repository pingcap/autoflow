import { jest } from '@jest/globals';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { getChatEngine } from '@/api/chat-engines';

const refresh = jest.fn();
jest.unstable_mockModule('next/navigation', () => ({ useRouter: () => ({ refresh }) }));
const { VerificationSettingsForm } = await import('./verification-settings-form');
const originalFetch = globalThis.fetch;
afterEach(() => { cleanup(); globalThis.fetch = originalFetch; });

test('legacy tokens stay out of page props and changing the verifier submits its new token once', async () => {
  const url = 'https://verification.example.test/one';
  const newUrl = 'https://verification.example.test/two';
  const saved = 'fixture-saved-token';
  const engine = { id: 42, name: 'Fixture', created_at: '2024-01-01T00:00:00Z', updated_at: '2024-01-01T00:00:00Z', deleted_at: null, is_default: false, is_public: false, llm_id: null, fast_llm_id: null, reranker_id: null, engine_options: { post_verification_url: url, post_verification_token: saved, post_verification_encrypted_token_v1: 'opaque-test-record' } };
  const fetch = jest.fn<typeof globalThis.fetch>()
    .mockResolvedValueOnce(Response.json(engine))
    .mockResolvedValue(new Response(null, { status: 204 }));
  globalThis.fetch = fetch;
  const read = await getChatEngine(engine.id);
  expect(JSON.stringify(read)).not.toContain(saved);
  expect(JSON.stringify(read)).not.toContain('opaque-test-record');
  expect(read.engine_options.post_verification_token_configured).toBe(true);
  render(<VerificationSettingsForm engineId={engine.id} savedUrl={url} configured />);
  const token = screen.getByLabelText('Verification service token') as HTMLInputElement;
  const destination = screen.getByLabelText('Verification service URL');
  expect(token.type).toBe('password');
  expect(token.value).toBe('');
  fireEvent.change(destination, { target: { value: newUrl } });
  expect(token.required).toBe(true);
  fireEvent.change(token, { target: { value: 'fixture-new-token' } });
  fireEvent.blur(token);
  expect(fetch).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByRole('button', { name: 'Save verification settings' }));
  await waitFor(() => expect(refresh).toHaveBeenCalledTimes(1));
  expect(token.value).toBe('');
  expect(fetch.mock.calls[1][0]).toContain('/admin/chat-engines/42/options');
  expect(fetch.mock.calls[1][1]?.method).toBe('PATCH');
  expect(JSON.parse(String(fetch.mock.calls[1][1]?.body))).toEqual({
    expected_verification_url: url, options: { post_verification_url: newUrl, post_verification_token: 'fixture-new-token' },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Remove saved token' }));
  await waitFor(() => expect(refresh).toHaveBeenCalledTimes(2));
  expect(JSON.parse(String(fetch.mock.calls[2][1]?.body))).toEqual({
    expected_verification_url: url, options: { post_verification_token: '' },
  });
});
