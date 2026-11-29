import { safeLoginCallback } from './safe-login-callback';

const origin = 'https://chat.example.org';

test.each([
  ['/settings/profile', '/settings/profile'],
  [origin + '/chats?page=2#recent', '/chats?page=2#recent'],
  ['/chats?topic=auth/login', '/chats?topic=auth/login'],
])('keeps the local destination %s', (referer, expected) => {
  expect(safeLoginCallback(referer, origin)).toBe(expected);
});

test.each([
  undefined,
  'https://docs.example.org/guide',
  'http://chat.example.org/settings',
  '/auth/login',
  origin + '/auth/login?source=menu',
  'https://reader@chat.example.org/settings',
  '/%ZZ',
])('uses the home page for an unsuitable referer', referer => {
  expect(safeLoginCallback(referer, origin)).toBe('/');
});
