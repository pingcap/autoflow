'use client';

import type { ProviderOption } from '@/api/providers';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Textarea } from '@/components/ui/textarea';
import { getErrorMessage } from '@/lib/errors';
import { modelConnectionUpdate, type ModelConnectionUpdate } from '@/lib/model-connection-update';
import { useEffect, useId, useState } from 'react';

export function ModelConnectionForm ({ config, withheldConfigRevision, provider, disabled = false, onSave }: {
  config: unknown;
  withheldConfigRevision?: string | null;
  provider?: Pick<ProviderOption, 'credentials_type' | 'credentials_description' | 'config_description'>;
  disabled?: boolean;
  onSave: (value: ModelConnectionUpdate) => Promise<unknown>;
}) {
  const id = useId();
  const original = withheldConfigRevision ? '' : JSON.stringify(config ?? {}, undefined, 2);
  const [configText, setConfigText] = useState(original);
  const [credential, setCredential] = useState('');
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  useEffect(() => { setConfigText(original); setCredential(''); setError(''); }, [original, withheldConfigRevision]);
  const locked = disabled || saving || !provider;
  const keepPrivateSettings = Boolean(withheldConfigRevision) && !configText.trim();
  const configChanged = configText !== original && !keepPrivateSettings;

  return (
    <form className="space-y-4" onSubmit={async event => {
      event.preventDefault();
      if (locked || !provider) return;
      setError('');
      setSaving(true);
      try {
        const keepStoredConfig = keepPrivateSettings || (configText === original && Array.isArray(config));
        const update = modelConnectionUpdate(keepStoredConfig ? undefined : configText, credential, provider.credentials_type);
        const expected = withheldConfigRevision
          ? { expected_config_revision: withheldConfigRevision }
          : { expected_config: config ?? null };
        await onSave({ ...update, ...expected });
        setCredential('');
      } catch (error) {
        setError(getErrorMessage(error));
      } finally {
        setSaving(false);
      }
    }}>
      <div className="space-y-2">
        <label htmlFor={`${id}-config`} className="text-sm font-medium">Model configuration</label>
        {provider?.config_description && <p className="text-sm text-muted-foreground">{provider.config_description}</p>}
        {withheldConfigRevision && <p className="text-sm text-muted-foreground">The stored settings may contain private values. Enter a complete replacement for legacy options. Leave this field blank to rotate credentials if the stored configuration meets the current provider requirements.</p>}
        <Textarea id={`${id}-config`} value={configText} onChange={event => setConfigText(event.target.value)} rows={8} maxLength={65536} disabled={locked} className="font-mono" />
      </div>
      <div className="space-y-2">
        <label htmlFor={`${id}-credentials`} className="text-sm font-medium">New credentials</label>
        <p className="text-sm text-muted-foreground">Re-enter credentials when changing connection settings. For tuning changes, leave this field blank to keep the current credentials.</p>
        {provider?.credentials_description && <p className="text-sm text-muted-foreground">{provider.credentials_description}</p>}
        {provider?.credentials_type === 'dict'
          ? <Textarea id={`${id}-credentials`} value={credential} onChange={event => setCredential(event.target.value)} rows={4} maxLength={65536} disabled={locked} autoComplete="off" spellCheck={false} placeholder="Credentials JSON" />
          : <Input id={`${id}-credentials`} type="password" value={credential} onChange={event => setCredential(event.target.value)} maxLength={65536} disabled={locked} autoComplete="new-password" />}
      </div>
      {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
      <Button type="submit" disabled={locked || (!configChanged && !credential.trim())}>{saving ? 'Saving' : 'Save model connection'}</Button>
    </form>
  );
}
