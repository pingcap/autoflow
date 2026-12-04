import { authenticationHeaders, handleResponse, requestUrl } from '@/lib/request';
import { z } from 'zod';

export interface MeInfo {
  id: string;
  email: string;
  is_active: boolean;
  is_superuser: boolean;
  admin_roles?: string[];
  is_verified: boolean;
}

const userSchema = z.object({
  id: z.string(),
  email: z.string(),
  is_active: z.boolean(),
  is_superuser: z.boolean(),
  admin_roles: z.array(z.string()).optional(),
  is_verified: z.boolean(),
});

export async function getMe (): Promise<MeInfo> {
  return await fetch(requestUrl('/api/v1/users/me'), {
    cache: 'no-store',
    headers: await authenticationHeaders(),
  })
    .then(handleResponse(userSchema));
}
