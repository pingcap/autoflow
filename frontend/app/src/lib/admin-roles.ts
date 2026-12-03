import type { MeInfo } from '@/api/users';

export type AdminRole = 'usage_analyst' | 'model_operator' | 'knowledge_base_operator';

export function hasAdminRole (me: MeInfo | undefined | null, role: AdminRole): boolean {
  return !!me && me.is_active && me.is_verified && (me.is_superuser || !!me.admin_roles?.includes(role));
}
