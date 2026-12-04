import { GET } from '@/app/(experimental)/experimental-features/route';

const original = process.env.BACKEND_CORS_ORIGINS;
afterEach(() => {
  if (original === undefined) delete process.env.BACKEND_CORS_ORIGINS;
  else process.env.BACKEND_CORS_ORIGINS = original;
});

function request (origin?: string) {
  return GET(new Request('https://chat.example/experimental-features', {
    headers: origin === undefined ? {} : { Origin: origin },
  }));
}

it('serves same-origin discovery without granting cross-origin reads by default', async () => {
  delete process.env.BACKEND_CORS_ORIGINS;
  const response = request();
  expect(response.status).toBe(200);
  expect(await response.json()).toEqual({ enable_message_post_verification: true });
  expect(response.headers.get('Vary')).toBe('Origin');
  expect(response.headers.get('Cache-Control')).toBe('private, no-store');
  expect(request('https://widget.example').headers.has('Access-Control-Allow-Origin')).toBe(false);
});

it.each([
  'https://one.example, HTTPS://Widget.Example:443/, http://localhost:4001',
  '["https://one.example","HTTPS://Widget.Example:443/","http://localhost:4001"]',
])('allows only registered origins for either supported settings format', configured => {
  process.env.BACKEND_CORS_ORIGINS = configured;
  for (const origin of ['https://widget.example', 'http://localhost:4001']) {
    const headers = request(origin).headers;
    expect(headers.get('Access-Control-Allow-Origin')).toBe(origin);
    expect(headers.get('Access-Control-Allow-Methods')).toBe('GET');
    expect(headers.has('Access-Control-Allow-Credentials')).toBe(false);
  }
  for (const origin of ['https://widget.example:8443', 'http://widget.example', 'https://other.example', 'null']) {
    expect(request(origin).headers.has('Access-Control-Allow-Origin')).toBe(false);
  }
});

it.each(['*', 'https://widget.example, https://*.example', 'https://widget.example/path', '["https://widget.example", null]', '[incomplete'])(
  'keeps an invalid allowlist closed', configured => {
    process.env.BACKEND_CORS_ORIGINS = configured;
    const response = request('https://widget.example');
    expect(response.headers.has('Access-Control-Allow-Origin')).toBe(false);
  },
);
