import { jest } from '@jest/globals';

const settings = { enable_post_verifications: true, enable_post_verifications_for_widgets: true };
const readSettings = jest.fn(async () => settings);
jest.unstable_mockModule('../api/site-settings', () => ({ getPublicSiteSettings: readSettings }));
jest.unstable_mockModule('../api/system', () => ({ getBootstrapStatus: async () => ({ bootstrapped: true }) }));
jest.unstable_mockModule('../lib/request', () => ({ requestUrl: (path: string) => new URL(path, 'https://chat.example') }));

const { loadConfig } = await import('../../../packages/widget-react/src/load-config');
afterEach(() => { jest.restoreAllMocks(); });

it('keeps the widget available with optional flags off when discovery is unavailable', async () => {
  const fetcher = jest.spyOn(globalThis, 'fetch')
    .mockRejectedValueOnce(new TypeError('Network error'))
    .mockResolvedValueOnce(new Response(null, { status: 503 }));
  for (let i = 0; i < 2; i++) {
    const config = await loadConfig();
    expect(config.settings).toEqual(settings);
    expect(config.experimentalFeatures.enable_message_post_verification).toBeFalsy();
  }
  expect(fetcher).toHaveBeenCalledTimes(2);
});

it('honors the deployment setting even when the feature flag is available', async () => {
  jest.spyOn(globalThis, 'fetch').mockImplementation(async () => Response.json({ enable_message_post_verification: true }));
  expect((await loadConfig()).experimentalFeatures.enable_message_post_verification).toBe(true);
  readSettings.mockResolvedValueOnce({ ...settings, enable_post_verifications_for_widgets: false });
  expect((await loadConfig()).experimentalFeatures.enable_message_post_verification).toBe(false);
});
