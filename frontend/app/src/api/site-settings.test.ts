import { jest } from '@jest/globals';
import { getAllSiteSettings } from './site-settings';

test('an old backend response cannot pass a saved credential into page props', async () => {
  const originalFetch = globalThis.fetch;
  const secret = 'legacy-test-credential';
  const item = { name: 'langfuse_secret_key', data_type: 'str', client: true, value: secret, default: secret, group: 'chat', description: 'Secret key' };
  const fetch = jest.fn<typeof globalThis.fetch>().mockResolvedValue(Response.json({ langfuse_secret_key: item }));
  globalThis.fetch = fetch;
  try {
    const catalog = await getAllSiteSettings();
    expect(fetch.mock.calls[0][1]?.cache).toBe('no-store');
    expect(catalog.langfuse_secret_key).toMatchObject({ value: null, default: '', configured: true, client: false });
    expect(JSON.stringify(catalog)).not.toContain(secret);
  } finally {
    globalThis.fetch = originalFetch;
  }
});
