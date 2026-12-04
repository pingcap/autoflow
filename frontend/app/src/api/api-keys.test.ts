import { jest } from '@jest/globals';
import { createApiKey, listApiKeys, type CreateApiKey } from '@/api/api-keys';

const grant: CreateApiKey = {
  description: 'Document search', scopes: ['retrieve:chunks'], knowledge_base_ids: [42],
  chat_engine_ids: [], expires_in_days: 7,
};

describe('scoped API key clients', () => {
  afterEach(() => { jest.restoreAllMocks(); });

  it.each([404, 405])('requires a backend upgrade on HTTP %d', async status => {
    const fetcher = jest.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(null, { status }));
    await expect(createApiKey(grant)).rejects.toThrow('Upgrade the API backend');
    expect(fetcher).toHaveBeenCalledTimes(1);
    const [url, init] = fetcher.mock.calls[0];
    expect(String(url)).toMatch(/\/api-keys\/scoped$/);
    expect(init).toMatchObject({ method: 'POST', body: JSON.stringify(grant) });
  });

  it('lists legacy key metadata during a rolling upgrade', async () => {
    const row = {
      id: 1, user_id: 'owner', description: 'Legacy', api_key_display: 'test....123',
      is_active: true, created_at: '2025-01-01T00:00:00Z', updated_at: '2025-01-01T00:00:00Z',
    };
    jest.spyOn(globalThis, 'fetch').mockResolvedValue(Response.json({
      items: [row], page: 1, pages: 1, size: 10, total: 1,
    }));
    const page = await listApiKeys();
    expect(page.items[0]).toMatchObject({ id: 1, scopes: null, expires_at: null });
  });
});
