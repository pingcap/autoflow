function azureChatConfig(env) {
  const base = env.E2E_AZURE_OPENAI_V1_BASE_URL;
  if (base) {
    if (!/^https:\/\/[a-z0-9-]+\.(?:services\.ai|openai)\.azure\.com\/openai\/v1\/?$/i.test(base)) {
      throw new Error('Set the Azure v1 base URL to the resource endpoint ending in /openai/v1/.');
    }
    if (!/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/.test(env.E2E_AZURE_OPENAI_DEPLOYMENT || '')) {
      throw new Error('Set the name of the deployed Azure chat model.');
    }
    return { api_base: new URL('/openai/v1/', base).href };
  }
  if (env.E2E_LLM_PROVIDER !== 'Azure OpenAI') return null;
  const rawEndpoint = env.E2E_AZURE_OPENAI_ENDPOINT || '';
  const apiVersion = env.E2E_AZURE_OPENAI_API_VERSION || '';
  const deployment = env.E2E_AZURE_OPENAI_DEPLOYMENT || '';
  // Only the exact Azure resource origin is trusted by this isolated test stack.
  if (!/^https:\/\/[a-z0-9-]+\.openai\.azure\.com\/?$/i.test(rawEndpoint)) {
    throw new Error('Set E2E_AZURE_OPENAI_ENDPOINT to the HTTPS origin of the Azure OpenAI resource.');
  }
  if (!/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/.test(apiVersion) ||
      !/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/.test(deployment)) {
    throw new Error('Set the Azure OpenAI API version and deployment name for E2E.');
  }
  return { azure_endpoint: new URL(rawEndpoint).origin, api_version: apiVersion, engine: deployment };
}

function chatTestSettings(env) {
  const config = azureChatConfig(env);
  if (config?.api_base) {
    if (!env.E2E_AZURE_OPENAI_API_KEY) {
      throw new Error('Set the dedicated Azure API key for the v1 chat test.');
    }
    return {
      provider: 'OpenAI Like',
      model: env.E2E_AZURE_OPENAI_DEPLOYMENT,
      credentials: env.E2E_AZURE_OPENAI_API_KEY,
      config,
    };
  }
  return {
    provider: env.E2E_LLM_PROVIDER,
    model: env.E2E_LLM_MODEL,
    credentials: env.E2E_LLM_CREDENTIALS,
    config,
  };
}

module.exports = { azureChatConfig, chatTestSettings };

if (require.main === module) {
  const config = azureChatConfig(process.env);
  process.stdout.write(JSON.stringify(config ? [new URL(config.api_base || config.azure_endpoint).origin] : []));
}
