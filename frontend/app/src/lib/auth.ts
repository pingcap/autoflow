import { getMe, type MeInfo } from '@/api/users';
import { hasAdminRole, type AdminRole } from '@/lib/admin-roles';
import { notFound, redirect } from 'next/navigation';
import { cache } from 'react';

export const auth = cache(() => getMe().catch(() => undefined));

export async function requireAuth (): Promise<MeInfo> {
  const me = await auth();
  if (!me) {
    redirect('/auth/login');
  }

  return me;
}

export async function requireSuperuser (): Promise<MeInfo> {
  const me = await requireAuth();
  if (!me.is_superuser) {
    notFound();
  }
  return me;
}

export async function requireAdminRole (role: AdminRole): Promise<MeInfo> {
  const me = await requireAuth();
  if (!hasAdminRole(me, role)) notFound();
  return me;
}
