import { jest } from '@jest/globals';
import { getChatMessageRecommendedQuestions } from '@/api/chats';

function result (questions: string[], missing = false) {
  return new Response(JSON.stringify(questions), {
    headers: missing ? { 'X-Recommendations-Cache': 'miss' } : {},
  });
}

describe('recommended question reads', () => {
  afterEach(() => { jest.restoreAllMocks(); });

  it('lets the owner populate a cache miss once without forcing regeneration', async () => {
    const fetcher = jest.spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(result([], true))
      .mockResolvedValueOnce(result(['Next?']));
    expect(await getChatMessageRecommendedQuestions(7, 'conversation', true)).toEqual(['Next?']);
    expect(fetcher.mock.calls).toHaveLength(2);
    const [url, init] = fetcher.mock.calls[1];
    expect(String(url)).toMatch(/recommended-questions\?refresh=false$/);
    expect(init).toMatchObject({ method: 'POST', credentials: 'include', headers: { 'X-Chat-Id': 'conversation' } });
  });

  it.each([
    { owner: false, missing: true, questions: [] },
    { owner: true, missing: false, questions: [] },
    { owner: true, missing: false, questions: ['Saved?'] },
  ])('reads the response without a write for %o', async ({ owner, missing, questions }) => {
    const fetcher = jest.spyOn(globalThis, 'fetch').mockResolvedValueOnce(result(questions, missing));
    expect(await getChatMessageRecommendedQuestions(7, 'conversation', owner)).toEqual(questions);
    expect(fetcher).toHaveBeenCalledTimes(1);
    expect(fetcher.mock.calls[0][1]).toMatchObject({ headers: { 'X-Chat-Id': 'conversation' } });
  });
});
