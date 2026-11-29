function azureChatConfig(env) {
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

module.exports = { azureChatConfig };

if (require.main === module) {
  const config = azureChatConfig(process.env);
  process.stdout.write(JSON.stringify(config ? [config.azure_endpoint] : []));
}
