import { jest } from '@jest/globals';
import type { NextRequest } from 'next/server';

jest.unstable_mockModule('../../../lib/request', () => ({ BASE_URL: 'https://example.test' }));
const { GET } = await import('./route');
const originalFetch = globalThis.fetch;
afterEach(() => { globalThis.fetch = originalFetch; jest.restoreAllMocks(); });

const request = {
  method: 'GET', headers: new Headers(), body: null,
  nextUrl: new URL('https://frontend.test/api/v1/example?question=fixture-private-query'),
} as NextRequest;

test('proxy forwards the query and logs only method and status', async () => {
  const fetch = jest.fn<typeof globalThis.fetch>().mockResolvedValue(new Response('fixture-result'));
  globalThis.fetch = fetch;
  const log = jest.spyOn(console, 'log').mockImplementation(() => {});
  expect(await (await GET(request)).text()).toBe('fixture-result');
  expect(String(fetch.mock.calls[0][0])).toBe('https://example.test/api/v1/example?question=fixture-private-query');
  expect(log).toHaveBeenCalledWith('[proxy]', 'GET', 200);
});

test('proxy failure omits upstream details from the log and the propagated error', async () => {
  globalThis.fetch = jest.fn<typeof globalThis.fetch>().mockRejectedValue(new Error('fixture-private-response'));
  const log = jest.spyOn(console, 'error').mockImplementation(() => {});
  await expect(GET(request)).rejects.toThrow(/^Upstream request failed$/);
  expect(log).toHaveBeenCalledWith('[proxy]', 'GET', 'Upstream request failed');
});
