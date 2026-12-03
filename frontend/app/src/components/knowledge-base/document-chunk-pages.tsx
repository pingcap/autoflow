'use client';

import { getKnowledgeBaseDocumentChunks } from '@/api/knowledge-base';
import { Button } from '@/components/ui/button';
import { type ReactNode, useState } from 'react';
import useSWR from 'swr';

type ChunkPage = Awaited<ReturnType<typeof getKnowledgeBaseDocumentChunks>>;

export function DocumentChunkPages ({ kbId, documentId, children }: {
  kbId: number,
  documentId: number,
  children: (page: ChunkPage | undefined, loading: boolean) => ReactNode,
}) {
  const [cursors, setCursors] = useState<(string | null)[]>([null]);
  const after = cursors[cursors.length - 1];
  const { data, isLoading, error, mutate } = useSWR(
    ['document-chunk-page', kbId, documentId, after],
    () => getKnowledgeBaseDocumentChunks(kbId, documentId, after),
    { revalidateOnFocus: false },
  );
  const next = data?.next_cursor;
  return (
    <>
      {children(data, isLoading)}
      {error && <p role="alert">Could not load chunks. <Button variant="link" onClick={() => void mutate()}>Retry</Button></p>}
      {data?.items.length === 0 && <p>No chunks on this page.</p>}
      {(cursors.length > 1 || next) && <nav aria-label="Document chunk pages" className="flex gap-2">
        <Button variant="outline" disabled={cursors.length === 1} onClick={() => setCursors(previous => previous.slice(0, -1))}>Previous</Button>
        <Button variant="outline" disabled={!next || isLoading} onClick={() => { if (next) setCursors(previous => [...previous, next]); }}>Next</Button>
      </nav>}
    </>
  );
}
