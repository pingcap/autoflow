import { jest } from '@jest/globals';
import type { MeInfo } from '../api/users';

const getMe = jest.fn<() => Promise<MeInfo>>();
jest.unstable_mockModule('../api/users', () => ({ getMe }));
jest.unstable_mockModule('../components/admin-page-layout', () => ({ AdminPageLayout: () => null }));
jest.unstable_mockModule('../app/(main)/knowledge-base-imports/imports', () => ({ KnowledgeBaseImports: () => null }));

jest.unstable_mockModule('../app/(main)/knowledge-base-imports/imports', () => ({ KnowledgeBaseImports: () => null }));
const { default: AdminLayout } = await import('../app/(main)/(admin)/layout');
const { default: UserLayout } = await import('../app/(main)/(user)/layout');

const member: MeInfo = {
  id: 'user-id', email: 'member@example.org', is_active: true, is_verified: true, is_superuser: false,
};

test('signed-out visitors are directed to login', async () => {
  getMe.mockRejectedValue(new Error('Unauthenticated'));
  await expect(AdminLayout({ children: 'Settings' })).rejects.toMatchObject({ digest: expect.stringContaining('/auth/login') });
});

test('ordinary members can open their own pages and cannot render the administration layout', async () => {
  getMe.mockResolvedValue(member);
  await expect(UserLayout({ children: 'My chats' })).resolves.toHaveProperty('props.children', 'My chats');
  await expect(AdminLayout({ children: 'Settings' })).rejects.toMatchObject({ digest: 'NEXT_HTTP_ERROR_FALLBACK;404' });
});

test('the administration layout renders for a superuser', async () => {
  getMe.mockResolvedValue({ ...member, is_superuser: true });
  await expect(AdminLayout({ children: 'Settings' })).resolves.toHaveProperty('props.children', 'Settings');
});

const { default: ModelLayout } = await import('../app/(main)/(model-admin)/layout');
const { default: UsageLayout } = await import('../app/(main)/(usage-admin)/layout');
const { default: ImportsPage } = await import('../app/(main)/knowledge-base-imports/page');

test('a model operator can open model settings and has no access to owner pages or usage statistics', async () => {
  getMe.mockResolvedValue({ ...member, admin_roles: ['model_operator'] });
  await expect(ModelLayout({ children: 'Models' })).resolves.toHaveProperty('props.children', 'Models');
  await expect(UsageLayout({ children: 'Usage' })).rejects.toMatchObject({ digest: 'NEXT_HTTP_ERROR_FALLBACK;404' });
  await expect(AdminLayout({ children: 'Settings' })).rejects.toMatchObject({ digest: 'NEXT_HTTP_ERROR_FALLBACK;404' });
});

test('a usage analyst can open the dashboard while model configuration stays restricted', async () => {
  getMe.mockResolvedValue({ ...member, admin_roles: ['usage_analyst'] });
  await expect(UsageLayout({ children: 'Usage' })).resolves.toHaveProperty('props.children', 'Usage');
  await expect(ModelLayout({ children: 'Models' })).rejects.toMatchObject({ digest: 'NEXT_HTTP_ERROR_FALLBACK;404' });
});

test('file operators open their own import workspace without broader administration', async () => {
  getMe.mockResolvedValue({ ...member, admin_roles: ['knowledge_base_operator'] });
  const page = await ImportsPage();
  expect(page.props.children.props.userId).toBe(member.id);
  await expect(AdminLayout({ children: 'Settings' })).rejects.toMatchObject({ digest: 'NEXT_HTTP_ERROR_FALLBACK;404' });
  getMe.mockResolvedValue({ ...member, admin_roles: ['usage_analyst'] });
  await expect(ImportsPage()).rejects.toMatchObject({ digest: 'NEXT_HTTP_ERROR_FALLBACK;404' });
});

test('the usage role opens the reports while the general administration layout stays restricted', async () => {
  const { default: UsageLayout } = await import('../app/(main)/(usage-admin)/layout');
  const notFound = { digest: 'NEXT_HTTP_ERROR_FALLBACK;404' };
  getMe.mockResolvedValue(member);
  await expect(UsageLayout({ children: 'Reports' })).rejects.toMatchObject(notFound);
  getMe.mockResolvedValue({ ...member, admin_roles: ['usage_analyst'] });
  await expect(UsageLayout({ children: 'Reports' })).resolves.toHaveProperty('props.children', 'Reports');
  await expect(AdminLayout({ children: 'Settings' })).rejects.toMatchObject(notFound);
  getMe.mockResolvedValue({ ...member, is_verified: false, admin_roles: ['usage_analyst'] });
  await expect(UsageLayout({ children: 'Reports' })).rejects.toMatchObject(notFound);
  getMe.mockResolvedValue({ ...member, is_superuser: true });
  await expect(UsageLayout({ children: 'Reports' })).resolves.toHaveProperty('props.children', 'Reports');
});

test('file import access follows its own session grant', async () => {
  const { default: ImportsPage } = await import('../app/(main)/knowledge-base-imports/page');
  getMe.mockResolvedValue({ ...member, admin_roles: ['knowledge_base_operator'] });
  await expect(ImportsPage()).resolves.toBeDefined();
  await expect(AdminLayout({ children: 'Settings' })).rejects.toMatchObject({ digest: 'NEXT_HTTP_ERROR_FALLBACK;404' });
  getMe.mockResolvedValue({ ...member, admin_roles: ['usage_analyst'] });
  await expect(ImportsPage()).rejects.toMatchObject({ digest: 'NEXT_HTTP_ERROR_FALLBACK;404' });
});
