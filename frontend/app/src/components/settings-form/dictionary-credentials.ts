import type { GeneralSettingsFieldAccessor } from '@/components/settings-form/GeneralSettingsField';
import { zodJsonText } from '@/lib/zod';
import { z } from 'zod';

type ProviderUpdate = { credentials?: string | object };

export const dictionaryCredentialSchema = zodJsonText().pipe(z.record(z.string(), z.unknown()));

export const dictionaryCredentialAccessor: GeneralSettingsFieldAccessor<ProviderUpdate, string | object> = {
  path: ['credentials'],
  get: () => '',
  set: (data, credentials) => ({ ...data, credentials }),
};
