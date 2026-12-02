import { jest } from '@jest/globals';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import type { ComponentProps } from 'react';
import { dictionaryCredentialSchema } from './dictionary-credentials';

const useProviders = () => ({ data: [{ provider: 'example', credentials_type: 'dict', default_credentials: {} }] });
jest.unstable_mockModule('../llm/hooks', () => ({ useLLMProviders: useProviders }));
jest.unstable_mockModule('../embedding-models/hooks', () => ({ useEmbeddingModelProviders: useProviders }));
jest.unstable_mockModule('../reranker/hooks', () => ({ useRerankerProviders: useProviders }));
jest.unstable_mockModule('next/navigation', () => ({ useRouter: () => ({ refresh () {} }) }));
jest.unstable_mockModule('../form/biz', () => ({ ProviderSelect: () => null }));
jest.unstable_mockModule('../form/widgets/CodeInput', () => ({
  CodeInput: ({ id, value, onChange }: ComponentProps<'textarea'>) => <textarea id={id} value={value} onChange={onChange} />,
}));

const { UpdateLlmForm } = await import('../llm/UpdateLLMForm');
const { UpdateEmbeddingModelForm } = await import('../embedding-models/UpdateEmbeddingModelForm');
const { UpdateRerankerForm } = await import('../reranker/UpdateRerankerForm');

const model = {
  id: 7, name: 'Example', model: 'example', provider: 'example', config: { region: 'local' },
  is_default: false, top_n: 3, vector_dimension: 16, created_at: new Date(), updated_at: new Date(),
};
const originalFetch = globalThis.fetch;
afterEach(() => { cleanup(); globalThis.fetch = originalFetch; });

test('saving the reranker default targets the reranker with the selected ID', async () => {
  const request = jest.fn<typeof fetch>().mockResolvedValue(Response.json(model));
  globalThis.fetch = request;
  render(<UpdateRerankerForm reranker={model} />);
  fireEvent.click(screen.getByRole('switch', { name: 'Is Default' }));
  fireEvent.click(await screen.findByRole('button', { name: 'Save' }));
  await waitFor(() => expect(request).toHaveBeenCalledTimes(1));
  const [url, options] = request.mock.calls[0];
  expect(String(url)).toMatch(/\/api\/v1\/admin\/reranker-models\/7\/set_default$/);
  expect(options?.method).toBe('PUT');
});

test('the current default reranker cannot be unset in isolation', () => {
  render(<UpdateRerankerForm reranker={{ ...model, is_default: true }} />);
  expect(screen.getByRole<HTMLButtonElement>('switch', { name: 'Is Default' }).disabled).toBe(true);
});

test.each([
  ['llms', () => <UpdateLlmForm llm={model} />],
  ['embedding-models', () => <UpdateEmbeddingModelForm embeddingModel={model} />],
  ['reranker-models', () => <UpdateRerankerForm reranker={model} />],
] as const)('%s sends a replacement credential dictionary and clears the editor after success', async (resource, makeForm) => {
  const request = jest.fn<typeof fetch>().mockResolvedValue(Response.json(model));
  globalThis.fetch = request;
  render(makeForm());
  const credentials = screen.getByRole<HTMLTextAreaElement>('textbox', { name: 'Credentials' });
  const config = screen.getByRole<HTMLTextAreaElement>('textbox', { name: 'Config' });
  expect(credentials.value).toBe('');
  expect(JSON.parse(config.value)).toEqual(model.config);
  fireEvent.change(credentials, { target: { value: '{"profile":"new"}' } });
  fireEvent.click(await screen.findByRole('button', { name: 'Save' }));
  await waitFor(() => expect(request).toHaveBeenCalledTimes(1));
  const [url, options] = request.mock.calls[0];
  expect(String(url)).toContain('/api/v1/admin/' + resource + '/7');
  expect(options?.method).toBe('PUT');
  expect(JSON.parse(String(options?.body))).toEqual({ credentials: { profile: 'new' } });
  await waitFor(() => expect(credentials.value).toBe(''));
  expect(JSON.parse(config.value)).toEqual(model.config);
});

test.each(['', 'null', '[]', '"text"'])('rejects a non-dictionary replacement %p', input => {
  expect(dictionaryCredentialSchema.safeParse(input).success).toBe(false);
});
