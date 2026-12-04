import { jest } from '@jest/globals';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';

const useProviders = () => ({ data: [{ provider: 'example', credentials_type: 'dict', default_credentials: {} }] });
jest.unstable_mockModule('./llm/hooks', () => ({ useLLMProviders: useProviders }));
jest.unstable_mockModule('./embedding-models/hooks', () => ({ useEmbeddingModelProviders: useProviders }));
jest.unstable_mockModule('./reranker/hooks', () => ({ useRerankerProviders: useProviders }));
jest.unstable_mockModule('next/navigation', () => ({ useRouter: () => ({ refresh () {} }) }));
jest.unstable_mockModule('./form/biz', () => ({ ProviderSelect: () => null }));
const { UpdateLlmForm } = await import('./llm/UpdateLLMForm');
const { UpdateEmbeddingModelForm } = await import('./embedding-models/UpdateEmbeddingModelForm');
const { UpdateRerankerForm } = await import('./reranker/UpdateRerankerForm');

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
  const credentials = screen.getByRole<HTMLTextAreaElement>('textbox', { name: 'New credentials' });
  const config = screen.getByRole<HTMLTextAreaElement>('textbox', { name: 'Model configuration' });
  expect(credentials.value).toBe('');
  expect(JSON.parse(config.value)).toEqual(model.config);
  fireEvent.change(config, { target: { value: '{"region":"secondary"}' } });
  fireEvent.change(credentials, { target: { value: '{"profile":"new"}' } });
  fireEvent.click(await screen.findByRole('button', { name: 'Save model connection' }));
  await waitFor(() => expect(request).toHaveBeenCalledTimes(1));
  const [url, options] = request.mock.calls[0];
  expect(String(url)).toContain('/api/v1/admin/' + resource + '/7');
  expect(options?.method).toBe('PUT');
  expect(JSON.parse(String(options?.body))).toEqual({ expected_config: model.config, config: { region: 'secondary' }, credentials: { profile: 'new' } });
  await waitFor(() => expect(credentials.value).toBe(''));
  expect(JSON.parse(config.value)).toEqual({ region: 'secondary' });
});

type PrivateModel = Omit<typeof model, 'config'> & { config: null, withheld_config_revision: string };

test.each([
  ['llms', (props: PrivateModel) => <UpdateLlmForm llm={props} />],
  ['embedding-models', (props: PrivateModel) => <UpdateEmbeddingModelForm embeddingModel={props} />],
  ['reranker-models', (props: PrivateModel) => <UpdateRerankerForm reranker={props} />],
] as const)('%s sends replacements for private settings with their revision', async (resource, makeForm) => {
  const request = jest.fn<typeof fetch>().mockResolvedValue(Response.json(model));
  globalThis.fetch = request;
  const revision = 'a'.repeat(64);
  render(makeForm({ ...model, config: null, withheld_config_revision: revision }));
  const config = screen.getByRole<HTMLTextAreaElement>('textbox', { name: 'Model configuration' });
  const credentials = screen.getByRole('textbox', { name: 'New credentials' });
  const submit = screen.getByRole<HTMLButtonElement>('button', { name: 'Save model connection' });
  expect(config.value).toBe('');
  fireEvent.change(credentials, { target: { value: '{"profile":"new"}' } });
  expect(submit.disabled).toBe(false);
  fireEvent.change(config, { target: { value: '{}' } });
  fireEvent.click(submit);
  await waitFor(() => expect(request).toHaveBeenCalledTimes(1));
  const [url, options] = request.mock.calls[0];
  expect(String(url)).toContain('/api/v1/admin/' + resource + '/7');
  expect(JSON.parse(String(options?.body))).toEqual({ config: {}, credentials: { profile: 'new' }, expected_config_revision: revision });
});

test('rotating credentials with a blank private configuration preserves the stored settings', async () => {
  const request = jest.fn<typeof fetch>().mockResolvedValue(Response.json(model));
  globalThis.fetch = request;
  const revision = 'b'.repeat(64);
  render(<UpdateLlmForm llm={{ ...model, config: null, withheld_config_revision: revision }} />);
  const submit = screen.getByRole<HTMLButtonElement>('button', { name: 'Save model connection' });
  expect(submit.disabled).toBe(true);
  fireEvent.change(screen.getByRole('textbox', { name: 'New credentials' }), { target: { value: '{"profile":"new"}' } });
  fireEvent.click(submit);
  await waitFor(() => expect(request).toHaveBeenCalledTimes(1));
  expect(JSON.parse(String(request.mock.calls[0][1]?.body))).toEqual({ credentials: { profile: 'new' }, expected_config_revision: revision });
});
