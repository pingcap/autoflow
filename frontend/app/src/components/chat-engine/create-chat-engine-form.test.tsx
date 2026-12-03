import { jest } from '@jest/globals';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import type { CreateChatEngineParams } from '@/api/chat-engines';

const create = jest.fn<(params: CreateChatEngineParams) => Promise<{ id: number }>>()
  .mockResolvedValue({ id: 2 });
jest.unstable_mockModule('../../api/chat-engines', () => ({ createChatEngine: create }));
jest.unstable_mockModule('next/navigation', () => ({ usePathname: () => '/chat-engines/create', useRouter: () => ({ push () {}, refresh () {} }) }));
jest.unstable_mockModule('../form/biz', () => ({ LLMSelect: () => null, RerankerSelect: () => null }));
jest.unstable_mockModule('../form/widgets/PromptInput', () => ({ PromptInput: () => null }));
jest.unstable_mockModule('./kb-list-select', () => ({
  KBListSelectForObjectValue: ({ onChange }: { onChange: (value: { id: number }[]) => void }) =>
    <button type="button" onClick={() => onChange([{ id: 7 }])}>Select test knowledge base</button>,
}));
const { CreateChatEngineForm } = await import('./create-chat-engine-form');

afterEach(() => { cleanup(); create.mockClear(); });

test.each([false, true])('creating an engine submits the selected visibility (publish: %s)', async publish => {
  render(<CreateChatEngineForm defaultChatEngineOptions={{}} />);
  const visibility = screen.getByRole('switch', { name: 'Is Public' });
  expect(visibility.getAttribute('aria-checked')).toBe('false');
  fireEvent.change(screen.getByPlaceholderText('Enter chat engine name'), { target: { value: 'Team search' } });
  fireEvent.click(screen.getByRole('button', { name: 'Select test knowledge base', hidden: true }));
  if (publish) fireEvent.click(visibility);
  fireEvent.submit(screen.getByRole('button', { name: 'Create Chat Engine' }).closest('form')!);
  await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
  expect(create.mock.calls[0][0]).toMatchObject({
    name: 'Team search',
    is_public: publish,
    engine_options: { knowledge_base: { linked_knowledge_bases: [{ id: 7 }] } },
  });
});
