import { AdminPageLayout } from '@/components/admin-page-layout';
import { requireAdminRole } from '@/lib/auth';
import { type ReactNode } from 'react';

export default async function Layout ({ children }: { children: ReactNode }) {
  await requireAdminRole('usage_analyst');
  return (
    <AdminPageLayout>
      {children}
    </AdminPageLayout>
  );
}
