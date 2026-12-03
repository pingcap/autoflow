/** @jest-environment node */
import { jest } from '@jest/globals';
import { createFileKnowledgeBase, listKnowledgeBases } from './knowledge-base';

const item = {
  id: 3, name: 'Handbook', description: null, index_methods: ['vector'],
  created_at: '2026-01-01T00:00:00Z', updated_at: '2026-01-01T00:00:00Z', creator: null,
};

afterEach(() => jest.restoreAllMocks());

test('the site-wide list accepts legacy knowledge bases without a creator', async () => {
  jest.spyOn(globalThis, 'fetch').mockResolvedValue(Response.json({ items: [item], total: 1, page: 1, size: 10, pages: 1 }));
  expect((await listKnowledgeBases({})).items[0].creator).toBeNull();
});

test('file operators create with default settings and receive a summary', async () => {
  const response = { ...item, creator: { id: 'operator' } };
  const fetch = jest.spyOn(globalThis, 'fetch').mockResolvedValue(Response.json(response));
  expect((await createFileKnowledgeBase('Handbook')).id).toBe(3);
  const [, request] = fetch.mock.calls[0];
  expect(request?.method).toBe('POST');
  expect(JSON.parse(String(request?.body))).toEqual({ name: 'Handbook', index_methods: ['vector'], data_sources: [] });
});
