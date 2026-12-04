'use client';

import { patchEngineOptions } from '@/api/chat-engines';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { getErrorMessage } from '@/lib/errors';
import { useRouter } from 'next/navigation';
import { useState } from 'react';
import { toast } from 'sonner';

export function VerificationSettingsForm ({ engineId, savedUrl, configured }: { engineId: number, savedUrl: string, configured: boolean }) {
  const router = useRouter();
  const [url, setUrl] = useState(savedUrl);
  const [token, setToken] = useState('');
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const changedUrl = url !== savedUrl;

  async function save (clear: boolean) {
    setSaving(true);
    setError('');
    try {
      const options = clear
        ? { post_verification_token: '' }
        : { post_verification_url: url, ...(token ? { post_verification_token: token } : {}) };
      await patchEngineOptions(engineId, options, savedUrl);
      setToken('');
      toast.success(clear ? 'Verification token removed.' : 'Verification settings saved.');
      router.refresh();
    } catch (error) {
      setError(getErrorMessage(error));
    } finally {
      setSaving(false);
    }
  }

  return (
    <form onSubmit={event => { event.preventDefault(); void save(false); }}>
      <fieldset disabled={saving} className="space-y-4">
        <label className="block space-y-2">
          <span>Verification service URL</span>
          <Input type="url" value={url} onChange={event => setUrl(event.target.value)} required={!!token} />
        </label>
        <label className="block space-y-2">
          <span>Verification service token</span>
          <Input type="password" autoComplete="new-password" value={token} onChange={event => setToken(event.target.value)} required={configured && changedUrl} placeholder={configured ? 'Enter a replacement token' : 'Enter a token'} />
        </label>
        {configured && changedUrl && <p>Enter a new token for the new URL, or remove the saved token first.</p>}
        {error && <p role="alert">{error}</p>}
        <div className="flex gap-2">
          <Button type="submit" disabled={!changedUrl && !token}>Save verification settings</Button>
          {configured && <Button type="button" variant="secondary" onClick={() => void save(true)}>Remove saved token</Button>}
        </div>
      </fieldset>
    </form>
  );
}
