import { authenticationHeaders, handleErrors, handleResponse, type Page, type PageParams, requestUrl, zodPage } from '@/lib/request';
import { zodJsonDate } from '@/lib/zod';
import { z, type ZodType } from 'zod';

export interface ChatEngine {
  id: number;
  name: string;
  updated_at: Date;
  created_at: Date;
  deleted_at: Date | null;
  engine_options: ChatEngineOptions;
  llm_id: number | null;
  fast_llm_id: number | null;
  reranker_id: number | null;
  is_default: boolean;
  is_public: boolean;
}

export interface CreateChatEngineParams {
  name: string;
  is_public?: boolean;
  engine_options: ChatEngineOptions;
  llm_id?: number | null;
  fast_llm_id?: number | null;
  reranker_id?: number | null;
}

export interface ChatEngineOptions {
  is_external_engine?: boolean;
  external_engine_config?: {
    enabled?: boolean;
    stream_chat_api_url?: string | null
  } | null;
  clarify_question?: boolean | null;
  further_questions?: boolean | null;
  knowledge_base?: ChatEngineKnowledgeBaseOptions | null;
  knowledge_graph?: ChatEngineKnowledgeGraphOptions | null;
  llm?: ChatEngineLLMOptions | null;
  post_verification_url?: string | null;
  post_verification_token?: string | null;
  post_verification_token_configured?: boolean;
  hide_sources?: boolean | null;
}

export function usesExternalEngine (options: ChatEngineOptions): boolean {
  return options.is_external_engine ?? !!options.external_engine_config?.stream_chat_api_url;
}

export interface ChatEngineKnowledgeBaseOptions {
  /**
   * @deprecated
   */
  linked_knowledge_base?: LinkedKnowledgeBaseOptions | null;
  linked_knowledge_bases?: { id: number }[] | null;
}

export interface ChatEngineKnowledgeGraphOptions {
  depth?: number | null;
  enabled?: boolean | null;
  include_meta?: boolean | null;
  with_degree?: boolean | null;
  using_intent_search?: boolean | null;
}

export type ChatEngineLLMOptions = {
  condense_question_prompt?: string | null
  text_qa_prompt?: string | null
  intent_graph_knowledge?: string | null
  normal_graph_knowledge?: string | null
  clarifying_question_prompt?: string | null
  generate_goal_prompt?: string | null
  further_questions_prompt?: string | null
}

/**
 * @deprecated
 */
export interface LinkedKnowledgeBaseOptions {
  id?: number | null;
}

const kbOptionsSchema = z.object({
  linked_knowledge_base: z.object({ id: z.number().nullable().optional() }).nullable().optional(),
  linked_knowledge_bases: z.object({ id: z.number() }).array().nullable().optional(),
}).passthrough();

const kgOptionsSchema = z.object({
  depth: z.number().nullable().optional(),
  enabled: z.boolean().nullable().optional(),
  include_meta: z.boolean().nullable().optional(),
  with_degree: z.boolean().nullable().optional(),
  using_intent_search: z.boolean().nullable().optional(),
}).passthrough() satisfies ZodType<ChatEngineKnowledgeGraphOptions>;

const llmOptionsSchema =
  z.object({
    condense_question_prompt: z.string().nullable().optional(),
    text_qa_prompt: z.string().nullable().optional(),
    intent_graph_knowledge: z.string().nullable().optional(),
    normal_graph_knowledge: z.string().nullable().optional(),
    clarifying_question_prompt: z.string().nullable().optional(),
    generate_goal_prompt: z.string().nullable().optional(),
    further_questions_prompt: z.string().nullable().optional(),
    // provider: z.string(),
    // reranker_provider: z.string(),
    // reranker_top_k: z.number(),
  }).passthrough() as ZodType<ChatEngineLLMOptions, any>;

const chatEngineOptionsSchema = z.object({
  is_external_engine: z.boolean().optional(),
  external_engine_config: z.object({
    enabled: z.boolean().optional(),
    stream_chat_api_url: z.string().optional().nullable(),
  }).nullable().optional(),
  clarify_question: z.boolean().nullable().optional(),
  further_questions: z.boolean().nullable().optional(),
  knowledge_base: kbOptionsSchema.nullable().optional(),
  knowledge_graph: kgOptionsSchema.nullable().optional(),
  llm: llmOptionsSchema.nullable().optional(),
  post_verification_url: z.string().nullable().optional(),
  post_verification_token: z.string().nullable().optional(),
  post_verification_token_configured: z.boolean().optional(),
  hide_sources: z.boolean().nullable().optional(),
}).passthrough()
  .refine(option => {
    if (!option.knowledge_base?.linked_knowledge_bases?.length) {
      if (option.knowledge_base?.linked_knowledge_base?.id != null) {
        // Frontend temporary migration. Should be removed after backend removed linked_knowledge_base field.
        option.knowledge_base.linked_knowledge_bases = [{
          id: option.knowledge_base.linked_knowledge_base.id,
        }];
        delete option.knowledge_base.linked_knowledge_base;
      }
    }
    return option;
  })
  .transform(({ post_verification_token, post_verification_encrypted_token_v1, ...options }) => {
    // Discard token values from older backends before serializing page props.
    if (post_verification_token != null || post_verification_encrypted_token_v1 != null) {
      options.post_verification_token_configured ??= Boolean(post_verification_token || post_verification_encrypted_token_v1);
    }
    return options;
  }) satisfies ZodType<ChatEngineOptions, any>;

const chatEngineSchema = z.object({
  id: z.number(),
  name: z.string(),
  updated_at: zodJsonDate(),
  created_at: zodJsonDate(),
  deleted_at: zodJsonDate().nullable(),
  engine_options: chatEngineOptionsSchema,
  llm_id: z.number().nullable(),
  fast_llm_id: z.number().nullable(),
  reranker_id: z.number().nullable(),
  is_default: z.boolean(),
  is_public: z.boolean(),
}) satisfies ZodType<ChatEngine, any>;

export async function getDefaultChatEngineOptions (): Promise<ChatEngineOptions> {
  return await fetch(requestUrl('/api/v1/admin/chat-engines-default-config'), {
    cache: 'no-store',
    headers: await authenticationHeaders(),
  })
    .then(handleResponse(chatEngineOptionsSchema));
}

export async function listChatEngines ({ page = 1, size = 10 }: PageParams = {}): Promise<Page<ChatEngine>> {
  return await fetch(requestUrl('/api/v1/admin/chat-engines', { page, size }), {
    cache: 'no-store',
    headers: await authenticationHeaders(),
  })
    .then(handleResponse(zodPage(chatEngineSchema)));
}

export async function getChatEngine (id: number): Promise<ChatEngine> {
  return await fetch(requestUrl(`/api/v1/admin/chat-engines/${id}`), {
    cache: 'no-store',
    headers: await authenticationHeaders(),
  })
    .then(handleResponse(chatEngineSchema));
}

export async function patchEngineOptions (id: number, options: ChatEngineOptions, expectedVerificationUrl?: string | null): Promise<void> {
  await fetch(requestUrl(`/api/v1/admin/chat-engines/${id}/options`), {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json', ...await authenticationHeaders() },
    body: JSON.stringify({ options, expected_verification_url: expectedVerificationUrl }),
  }).then(handleErrors);
}

export async function updateChatEngine (id: number, partial: Partial<Pick<ChatEngine, 'name' | 'llm_id' | 'fast_llm_id' | 'reranker_id' | 'engine_options' | 'is_default'>>): Promise<void> {
  await fetch(requestUrl(`/api/v1/admin/chat-engines/${id}`), {
    method: 'PUT',
    headers: {
      'Content-Type': 'application/json',
      ...await authenticationHeaders(),
    },
    body: JSON.stringify(partial),
  })
    .then(handleErrors);
}

export async function createChatEngine (create: CreateChatEngineParams) {
  return await fetch(requestUrl(`/api/v1/admin/chat-engines`), {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...await authenticationHeaders(),
    },
    body: JSON.stringify(create),
  })
    .then(handleResponse(chatEngineSchema));
}

export async function deleteChatEngine (id: number): Promise<void> {
  await fetch(requestUrl(`/api/v1/admin/chat-engines/${id}`), {
    method: 'DELETE',
    headers: {
      ...await authenticationHeaders(),
    },
  })
    .then(handleErrors);
}

export async function listPublicChatEngines ({ page = 1, size = 10 }: PageParams = {}): Promise<Page<ChatEngine>> {
  return await fetch(requestUrl('/api/v1/chat-engines', { page, size }), {
    headers: await authenticationHeaders(),
  })
    .then(handleResponse(zodPage(chatEngineSchema)));
}

export async function getPublicChatEngine (id: number): Promise<ChatEngine> {
  return await fetch(requestUrl(`/api/v1/chat-engines/${id}`), {
    headers: await authenticationHeaders(),
  })
    .then(handleResponse(chatEngineSchema));
}
