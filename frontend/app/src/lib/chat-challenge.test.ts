import { jest } from '@jest/globals';

const originalFetch = global.fetch;
const configFetch = jest.fn<typeof fetch>();
beforeEach(() => {
  jest.resetModules();
  configFetch.mockReset();
  global.fetch = configFetch;
});
afterEach(() => {
  global.fetch = originalFetch;
  Reflect.deleteProperty(window, 'grecaptcha');
  jest.restoreAllMocks();
});

test('off mode needs no third-party script or proof', async () => {
  configFetch.mockResolvedValue(Response.json({ mode: 'off' }));
  const append = jest.spyOn(document.head, 'appendChild');
  const { chatChallengeHeaders } = await import('./chat-challenge');
  const result = await chatChallengeHeaders('/config', new Headers());
  expect(result.has('X-Recaptcha-Token')).toBe(false);
  expect(append).not.toHaveBeenCalled();
});

test.each(['v3', 'enterprise'])('%s mode obtains a fresh proof per submission', async mode => {
  configFetch.mockImplementation(async () => Response.json({ mode, site_key: 'public-key' }));
  const execute = jest.fn<(key: string, opts: { action: string }) => Promise<string>>()
    .mockResolvedValueOnce('first').mockResolvedValueOnce('second');
  const api = { ready: (f: () => void) => f(), execute };
  Object.defineProperty(window, 'grecaptcha', { configurable: true, value: mode === 'enterprise' ? { enterprise: api } : api });
  const append = jest.spyOn(document.head, 'appendChild').mockImplementation(node => {
    const script = node as unknown as HTMLScriptElement;
    expect(script.src).toBe(`https://www.google.com/recaptcha/${mode === 'v3' ? 'api' : 'enterprise'}.js?render=public-key`);
    queueMicrotask(() => script.dispatchEvent(new Event('load')));
    return node;
  });
  const { chatChallengeHeaders } = await import('./chat-challenge');
  const first = await chatChallengeHeaders('/config', new Headers());
  const second = await chatChallengeHeaders('/config', new Headers());
  expect([first.get('X-Recaptcha-Token'), second.get('X-Recaptcha-Token')]).toEqual(['first', 'second']);
  expect(append).toHaveBeenCalledTimes(1);
  expect(execute).toHaveBeenCalledWith('public-key', { action: 'chat' });
});

test('a configuration or script error stops the submission', async () => {
  const { chatChallengeHeaders } = await import('./chat-challenge');
  configFetch.mockResolvedValueOnce(new Response('', { status: 503 }));
  await expect(chatChallengeHeaders('/config', new Headers())).rejects.toThrow();
  configFetch.mockResolvedValueOnce(Response.json({ mode: 'v3', site_key: 'public-key' }));
  jest.spyOn(document.head, 'appendChild').mockImplementation(node => {
    queueMicrotask(() => node.dispatchEvent(new Event('error')));
    return node;
  });
  await expect(chatChallengeHeaders('/config', new Headers())).rejects.toThrow('could not load');
});
