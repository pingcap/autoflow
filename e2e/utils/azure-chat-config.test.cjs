const assert = require('node:assert/strict');
const test = require('node:test');
const { azureChatConfig } = require('./azure-chat-config.cjs');

const example = {
  E2E_LLM_PROVIDER: 'Azure OpenAI',
  E2E_AZURE_OPENAI_ENDPOINT: 'https://example.openai.azure.com/',
  E2E_AZURE_OPENAI_API_VERSION: '2024-10-21',
  E2E_AZURE_OPENAI_DEPLOYMENT: 'chat-test',
};

test('an Azure chat uses the exact resource, deployment and API version', () => {
  assert.deepEqual(azureChatConfig(example), {
    azure_endpoint: 'https://example.openai.azure.com', api_version: '2024-10-21', engine: 'chat-test',
  });
});

test('other providers do not change the test origin list', () => {
  assert.equal(azureChatConfig({ E2E_LLM_PROVIDER: 'OpenAI' }), null);
});

test('incomplete deployment settings fail before the stack starts', () => {
  for (const name of ['E2E_AZURE_OPENAI_ENDPOINT', 'E2E_AZURE_OPENAI_API_VERSION', 'E2E_AZURE_OPENAI_DEPLOYMENT']) {
    assert.throws(() => azureChatConfig({ ...example, [name]: '' }));
  }
  for (const endpoint of ['https://example.test', 'https://example.openai.azure.com/chat']) {
    assert.throws(() => azureChatConfig({ ...example, E2E_AZURE_OPENAI_ENDPOINT: endpoint }));
  }
});
