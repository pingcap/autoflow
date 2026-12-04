import { jest } from '@jest/globals';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { getAllSiteSettings } from '@/api/site-settings';

const refresh = jest.fn();
jest.unstable_mockModule('next/navigation', () => ({ useRouter: () => ({ refresh }) }));
const { LangfuseSettings } = await import('./IntegrationsSettings');
const originalFetch = globalThis.fetch;
afterEach(() => { cleanup(); globalThis.fetch = originalFetch; });

test('a legacy response can populate the form without sending a saved key to the page', async () => {
  const old = 'test-saved-value';
  const item = { name: 'langfuse_secret_key', value: old, default: old, data_type: 'str', client: true, group: 'integration', description: 'Secret key' };
  const fetch = jest.fn<typeof globalThis.fetch>()
    .mockResolvedValueOnce(Response.json({ langfuse_secret_key: item }))
    .mockResolvedValue(new Response(null, { status: 204 }));
  globalThis.fetch = fetch;
  const catalog = await getAllSiteSettings();
  expect(fetch.mock.calls[0][1]?.cache).toBe('no-store');
  expect(catalog.langfuse_secret_key).toMatchObject({ value: null, default: '', configured: true, client: false });
  expect(JSON.stringify(catalog)).not.toContain(old);

  render(<LangfuseSettings schema={catalog} />);
  const input = screen.getByLabelText('Langfuse secret key') as HTMLInputElement;
  const save = screen.getByRole('button', { name: 'Save key' }) as HTMLButtonElement;
  const remove = screen.getByRole('button', { name: 'Remove saved key' }) as HTMLButtonElement;
  expect(input.type).toBe('password');
  expect(input.value).toBe('');
  expect(save.disabled).toBe(true);
  expect(document.body.innerHTML).not.toContain(old);
  expect(fetch).toHaveBeenCalledTimes(1);

  fireEvent.change(input, { target: { value: 'test-replacement' } });
  fireEvent.blur(input);
  expect(remove.disabled).toBe(true);
  expect(fetch).toHaveBeenCalledTimes(1);
  fireEvent.click(save);
  await waitFor(() => expect(input.value).toBe(''));
  expect(fetch.mock.calls[1][1]).toMatchObject({ method: 'PUT', body: JSON.stringify({ value: 'test-replacement' }) });
  fireEvent.click(remove);
  await waitFor(() => expect(refresh).toHaveBeenCalledTimes(2));
  expect(fetch.mock.calls[2][1]).toMatchObject({ method: 'PUT', body: JSON.stringify({ value: '' }) });
});
