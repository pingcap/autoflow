import { jest } from '@jest/globals';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { Suspense } from 'react';
import { SWRConfig } from 'swr';

const getPages = jest.fn(async (_kb: number, _doc: number, cursor: string | null) => ({
  document_name: 'Manual',
  items: [{ id: cursor ? 'second' : 'first', hash: 'hash', text: 'Sample', meta: {}, source_uri: 'sample.txt' }],
  next_cursor: cursor ? null : 'first',
}));
const getVector = jest.fn(async (_kb: number, _doc: number, _chunk: string) => [1, 0, 0]);
jest.unstable_mockModule('../../api/knowledge-base', () => ({
  getKnowledgeBaseDocumentChunks: getPages,
  getDocumentChunkEmbedding: getVector,
}));
jest.unstable_mockModule('./hooks', () => ({ useKnowledgeBase: () => ({ knowledgeBase: { name: 'KB' } }) }));
jest.unstable_mockModule('../form/widgets/CodeInput', () => ({ CodeInput: ({ value }: { value: string }) => <pre>{value}</pre> }));
jest.unstable_mockModule('../admin-page-heading', () => ({ AdminPageHeading: () => null }));
const { default: DocumentChunksPage } = await import('../../app/(main)/(admin)/knowledge-bases/[id]/(special)/documents/[documentId]/chunks/page');

async function openPage () {
  await act(async () => {
    render(<SWRConfig value={{ provider: () => new Map(), shouldRetryOnError: false }}>
      <Suspense fallback={<p>Loading</p>}>
        <DocumentChunksPage params={Promise.resolve({ id: '8', documentId: '13' })} />
      </Suspense>
    </SWRConfig>);
  });
}

test('navigates one page at a time and loads only a selected embedding', async () => {
  await openPage();
  await screen.findByText('first');
  expect(getPages).toHaveBeenCalledWith(8, 13, null);
  expect(getVector).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: 'Next' }));
  await screen.findByText('second');
  expect(getPages).toHaveBeenCalledWith(8, 13, 'first');
  expect(screen.queryByText('first')).toBeNull();
  expect(getVector).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: 'Show embedding' }));
  await waitFor(() => expect(getVector).toHaveBeenCalledWith(8, 13, 'second'));
  expect(getVector).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByRole('button', { name: 'Previous' }));
  await screen.findByText('first');
  expect(getVector).toHaveBeenCalledTimes(1);
});

test('offers retry when a chunk page fails to load', async () => {
  getPages.mockRejectedValueOnce(new Error('Temporary'));
  await openPage();
  await screen.findByRole('alert');
  fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
  await screen.findByText('first');
  expect(getVector).not.toHaveBeenCalled();
});
