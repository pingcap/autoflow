const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const test = require('node:test');
const { azureChatConfig, chatTestSettings } = require('./azure-chat-config.cjs');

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

const foundry = {
  ...example,
  E2E_AZURE_OPENAI_V1_BASE_URL: 'https://example.services.ai.azure.com/openai/v1',
  E2E_AZURE_OPENAI_API_KEY: 'azure-test-fixture',
  E2E_LLM_CREDENTIALS: 'legacy-test-fixture',
};

test('Foundry v1 uses the deployed model and its own credential', () => {
  assert.deepEqual(chatTestSettings(foundry), {
    provider: 'OpenAI Like',
    model: 'chat-test',
    credentials: 'azure-test-fixture',
    config: { api_base: 'https://example.services.ai.azure.com/openai/v1/' },
  });
  assert.throws(() => chatTestSettings({ ...foundry, E2E_AZURE_OPENAI_API_KEY: '' }), /dedicated Azure API key/);
  assert.throws(() => chatTestSettings({ ...foundry, E2E_AZURE_OPENAI_DEPLOYMENT: '' }), /deployed Azure chat model/);
});

test('the stack receives only the selected Azure resource origin', () => {
  const output = execFileSync(process.execPath, [require.resolve('./azure-chat-config.cjs')], {
    env: foundry,
    encoding: 'utf8',
  });
  assert.deepEqual(JSON.parse(output), ['https://example.services.ai.azure.com']);
  for (const base of ['https://example.test/openai/v1/', 'https://example.services.ai.azure.com/other']) {
    assert.throws(() => azureChatConfig({ ...foundry, E2E_AZURE_OPENAI_V1_BASE_URL: base }), /v1 base URL/);
  }
});

test('an existing chat provider keeps its model and credential', () => {
  assert.deepEqual(chatTestSettings({
    E2E_LLM_PROVIDER: 'OpenAI', E2E_LLM_MODEL: 'chat-model', E2E_LLM_CREDENTIALS: 'legacy-test-fixture',
  }), { provider: 'OpenAI', model: 'chat-model', credentials: 'legacy-test-fixture', config: null });
});

test('incomplete deployment settings fail before the stack starts', () => {
  for (const name of ['E2E_AZURE_OPENAI_ENDPOINT', 'E2E_AZURE_OPENAI_API_VERSION', 'E2E_AZURE_OPENAI_DEPLOYMENT']) {
    assert.throws(() => azureChatConfig({ ...example, [name]: '' }));
  }
  for (const endpoint of ['https://example.test', 'https://example.openai.azure.com/chat']) {
    assert.throws(() => azureChatConfig({ ...example, E2E_AZURE_OPENAI_ENDPOINT: endpoint }));
  }
});
