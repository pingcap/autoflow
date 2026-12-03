import { ChatMessageRole, type Chat } from '@/api/chats';
import { AuthProvider } from '@/components/auth/AuthProvider';
import { ChatController } from '@/components/chat/chat-controller';
import { ChatControllerProvider } from '@/components/chat/chat-hooks';
import { LegacyChatMessageController } from '@/components/chat/chat-message-controller';
import { createExampleInitialChatMessage } from '@/components/chat/testutils';
import { ExperimentalFeaturesProvider } from '@/experimental/experimental-features-provider';
import { jest } from '@jest/globals';
import { render, screen } from '@testing-library/react';

jest.unstable_mockModule('./debug-info', () => ({ DebugInfo: () => null }));
jest.unstable_mockModule('../../experimental/chat-verify-service/message-verify', () => ({
  MessageVerify: () => <span>Verification report mounted</span>,
}));
const { ConversationMessageGroups } = await import('./conversation-message-groups');

test.each([
  { admin: undefined, enabled: true, hideSources: false, visible: false },
  { admin: false, enabled: true, hideSources: false, visible: false },
  { admin: true, enabled: false, hideSources: false, visible: false },
  { admin: true, enabled: true, hideSources: true, visible: false },
  { admin: true, enabled: true, hideSources: false, visible: true },
])('mounts the verifier for the configured reader ($admin, $enabled, $hideSources)', ({ admin, enabled, hideSources, visible }) => {
  const user = new LegacyChatMessageController({ ...createExampleInitialChatMessage(), role: ChatMessageRole.user }, undefined);
  const chat: Chat = {
    id: 'chat', title: 'Example', engine_id: 1,
    engine_options: { hide_sources: hideSources } as Chat['engine_options'],
    created_at: new Date(), updated_at: new Date(), deleted_at: null,
    browser_id: null, user_id: null, origin: null,
  };
  const me = admin === undefined ? undefined : { id: 'reader', email: 'reader@example.test', is_superuser: admin, is_verified: true, is_active: true };
  render(
    <AuthProvider me={me} isLoading={false} isValidating={false} reload={() => {}}>
      <ExperimentalFeaturesProvider features={{ enable_message_post_verification: enabled }}>
        <ChatControllerProvider controller={new ChatController(chat)}>
          <ConversationMessageGroups canContinue={false} groups={[{
            user, assistant: undefined, hasFirstAssistantMessage: false, hasLastAssistantMessage: false, hasLastUserMessage: true,
          }]} />
        </ChatControllerProvider>
      </ExperimentalFeaturesProvider>
    </AuthProvider>,
  );
  const debugEnabled = !process.env.NEXT_PUBLIC_IS_WIDGET && !process.env.NEXT_PUBLIC_DISABLE_DEBUG_PANEL;
  expect(Boolean(screen.queryByText('Verification report mounted'))).toBe(visible && debugEnabled);
});
