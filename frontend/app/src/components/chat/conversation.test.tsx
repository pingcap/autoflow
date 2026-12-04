import { jest } from '@jest/globals';
import { act, fireEvent, render, screen } from '@testing-library/react';

jest.unstable_mockModule('@/components/chat-engine/hooks', () => ({
  useAllChatEngines: () => ({ data: [], isLoading: false }),
}));
const { Conversation } = await import('@/components/chat/conversation');

test('disables sending until the input contains non-whitespace text', async () => {
  const { unmount } = render(<Conversation chat={undefined} history={[]} open />);
  const textarea = await screen.findByPlaceholderText('Input your question here...');
  const button = screen.getByRole<HTMLButtonElement>('button');
  expect(button.disabled).toBe(true);

  for (const value of [' ', ' \t', 'foo', '']) {
    await act(async () => { fireEvent.change(textarea, { target: { value } }); });
    expect(button.disabled).toBe(!value.trim());
  }

  await act(async () => { unmount(); });
});
