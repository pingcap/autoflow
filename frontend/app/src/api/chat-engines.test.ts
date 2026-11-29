import { usesExternalEngine } from '@/api/chat-engines';

describe('external engine display', () => {
  it('recognizes a public engine from its capability flag', () => {
    expect(usesExternalEngine({ is_external_engine: true })).toBe(true);
    expect(usesExternalEngine({ is_external_engine: false })).toBe(false);
  });

  it('recognizes older or administrator configurations', () => {
    const options = { external_engine_config: { stream_chat_api_url: 'https://example.test/stream' } };
    expect(usesExternalEngine(options)).toBe(true);
    expect(usesExternalEngine({ ...options, is_external_engine: false })).toBe(false);
    expect(usesExternalEngine({})).toBe(false);
  });
});
