import { safeLoginCallback } from './safe-login-callback';

const origin = 'https://chat.example.com';

test.each([
  undefined, '', 'https://attacker.example/collect', '//attacker.example',
  'javascript:alert(1)', 'data:text/html,hello', '/\\attacker.example',
  '/%2f/attacker.example', '/%5cattacker.example', '/%zz',
  'https://user:password@chat.example.com/path', '/auth/login?next=/admin',
  '/%61uth/login', '\nhttps://attacker.example', 'a'.repeat(2049),
])('rejects unsafe login callback %s', url => {
  expect(safeLoginCallback(url, origin)).toBe('/');
});

test.each(['/chats/123?q=ok#latest', `${origin}/chats/123?q=ok#latest`])('preserves a local route', url => {
  expect(safeLoginCallback(url, origin)).toBe('/chats/123?q=ok#latest');
});

const formOrigin = 'https://chat.example.org';

test.each([
  ['/settings/profile', '/settings/profile'],
  [formOrigin + '/chats?page=2#recent', '/chats?page=2#recent'],
  ['/chats?topic=auth/login', '/chats?topic=auth/login'],
])('keeps the local destination %s', (referer, expected) => {
  expect(safeLoginCallback(referer, formOrigin)).toBe(expected);
});

test.each([
  undefined,
  'https://docs.example.org/guide',
  'http://chat.example.org/settings',
  '/auth/login',
  formOrigin + '/auth/login?source=menu',
  'https://reader@chat.example.org/settings',
  '/%ZZ',
])('uses the home page for an unsuitable referer', referer => {
  expect(safeLoginCallback(referer, formOrigin)).toBe('/');
});
