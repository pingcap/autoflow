import { AdminPageLayout } from '@/components/admin-page-layout';
import { requireAdminRole } from '@/lib/auth';
import { KnowledgeBaseImports } from './imports';

export default async function KnowledgeBaseImportsPage () {
  const me = await requireAdminRole('knowledge_base_operator');
  return <AdminPageLayout><KnowledgeBaseImports key={me.id} userId={me.id} /></AdminPageLayout>;
}
