'use client';

import { type AllSettings, updateSiteSetting } from '@/api/site-settings';
import { SettingsField } from '@/components/settings/SettingsField';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { useRouter } from 'next/navigation';
import { useState } from 'react';
import { toast } from 'sonner';

export function IntegrationsSettings ({ schema, showPostVerificationSettings }: { schema: AllSettings, showPostVerificationSettings: boolean }) {
  return (
    <div className="space-y-8 max-w-screen-md">
      <LangfuseSettings schema={schema} />
      {showPostVerificationSettings && <ExperimentalPostVerificationSettings schema={schema} />}
    </div>
  );
}

export function LangfuseSettings ({ schema, hideTitle, disabled, onChanged }: { schema: AllSettings, hideTitle?: boolean, disabled?: boolean, onChanged?: () => void }) {
  return (
    <section className="space-y-6">
      {!hideTitle && <h2 className="text-lg font-medium">Langfuse</h2>}
      <SettingsField name="langfuse_public_key" item={schema.langfuse_public_key} onChanged={onChanged} disabled={disabled} />
      <LangfuseSecretField configured={!!schema.langfuse_secret_key?.configured} onChanged={onChanged} disabled={disabled} />
      <SettingsField name="langfuse_host" item={schema.langfuse_host} onChanged={onChanged} disabled={disabled} />
    </section>
  );
}

function LangfuseSecretField ({ configured, disabled, onChanged }: { configured: boolean, disabled?: boolean, onChanged?: () => void }) {
  const router = useRouter();
  const [secret, setSecret] = useState('');
  const [saving, setSaving] = useState(false);

  async function save (value: string) {
    setSaving(true);
    try {
      await updateSiteSetting('langfuse_secret_key', value);
      setSecret('');
      toast.success(value ? 'Secret key saved.' : 'Secret key removed.');
      router.refresh();
      onChanged?.();
    } catch {
      toast.error('Unable to update the Langfuse secret key.');
    } finally {
      setSaving(false);
    }
  }

  return (
    <form onSubmit={event => { event.preventDefault(); if (secret) void save(secret); }}>
      <fieldset className="space-y-2" disabled={disabled || saving}>
        <label className="block space-y-2">
          <span>Langfuse secret key</span>
          <Input type="password" autoComplete="new-password" value={secret} onChange={event => setSecret(event.target.value)} placeholder={configured ? 'Enter a replacement key' : 'Enter a secret key'} />
        </label>
        <div className="flex gap-2">
          <Button type="submit" disabled={!secret}>Save key</Button>
          {configured && <Button type="button" variant="secondary" disabled={!!secret} onClick={() => void save('')}>Remove saved key</Button>}
        </div>
      </fieldset>
    </form>
  );
}

export function ExperimentalPostVerificationSettings ({ schema, hideTitle, disabled, onChanged }: { schema: AllSettings, hideTitle?: boolean, disabled?: boolean, onChanged?: () => void }) {
  return (
    <section className="space-y-6">
      {!hideTitle && <h2 className="text-lg font-medium">[Experimental] Post verifications</h2>}
      <SettingsField name="enable_post_verifications" item={schema.enable_post_verifications} onChanged={onChanged} disabled={disabled} />
      <SettingsField name="enable_post_verifications_for_widgets" item={schema.enable_post_verifications_for_widgets} onChanged={onChanged} disabled={disabled} />
    </section>
  );
}
