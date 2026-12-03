'use client';

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { getDocumentChunkEmbedding } from '@/api/knowledge-base';
import { DocumentChunkPages } from '@/components/knowledge-base/document-chunk-pages';
import { Button } from '@/components/ui/button';

import { AdminPageHeading } from '@/components/admin-page-heading';
import { CodeInput } from '@/components/form/widgets/CodeInput';
import { DateFormat } from '@/components/date-format';
import { Loader2Icon } from 'lucide-react';
import { use, useState } from 'react';
import { useKnowledgeBase } from '@/components/knowledge-base/hooks';
import useSWR from 'swr';

export default function DocumentChunksPage(props: { params: Promise<{ id: string, documentId: string }> }) {
  const params = use(props.params);
  const kbId = parseInt(decodeURIComponent(params.id));
  const documentId = parseInt(decodeURIComponent(params.documentId));
  const { knowledgeBase } = useKnowledgeBase(kbId);

  return (
    <DocumentChunkPages key={`${kbId}/${documentId}`} kbId={kbId} documentId={documentId}>
      {(page, loading) => <>
        <AdminPageHeading
          breadcrumbs={[
            { title: 'Knowledge Bases', url: '/knowledge-bases', docsUrl: 'https://autoflow.tidb.ai/knowledge-base' },
            { title: knowledgeBase?.name ?? <Loader2Icon className="size-4 animate-spin repeat-infinite" />, url: `/knowledge-bases/${kbId}` },
            { title: page?.document_name ?? <Loader2Icon className="size-4 animate-spin repeat-infinite" /> },
            { title: 'Chunks' },
          ]}
        />
        <div className="space-y-6 max-w-screen-sm">
          {loading && <p role="status">Loading chunks…</p>}
          {page?.items.map(chunk => (
            <Card key={chunk.id}>
              <CardHeader>
                <CardTitle className="text-base">
                  {chunk.id}
                </CardTitle>
                <CardDescription className="text-xs">
                  Hash: <code>{chunk.hash}</code>
                  <br />
                  Source: {chunk.source_uri}
                  <br />
                  Updated At: {chunk.updated_at && <DateFormat date={chunk.updated_at} />}
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <section className="space-y-2">
                  <h4>Meta</h4>
                  <CodeInput disabled language="json" value={JSON.stringify(chunk.meta, undefined, 2)} />
                </section>
                <section className="space-y-2">
                  <h4>Content</h4>
                  <CodeInput className="h-96" disabled language="markdown" value={chunk.text} />
                </section>
                <section className="space-y-2">
                  <h4>Embedding</h4>
                  <ChunkEmbedding kbId={kbId} documentId={documentId} chunkId={chunk.id} />
                </section>
              </CardContent>
            </Card>
          ))}
        </div>
      </>}
    </DocumentChunkPages>
  );
}
function ChunkEmbedding ({ kbId, documentId, chunkId }: { kbId: number, documentId: number, chunkId: string }) {
  const [open, setOpen] = useState(false);
  const { data, isLoading, error, mutate } = useSWR(
    open ? ['chunk-embedding', kbId, documentId, chunkId] : null,
    () => getDocumentChunkEmbedding(kbId, documentId, chunkId),
    { revalidateOnFocus: false },
  );
  return (
    <>
      <Button variant="outline" aria-expanded={open} onClick={() => setOpen(!open)}>{open ? 'Hide embedding' : 'Show embedding'}</Button>
      {open && isLoading && <p role="status">Loading embedding…</p>}
      {open && error && <p role="alert">Could not load the embedding. <Button variant="link" onClick={() => void mutate()}>Retry</Button></p>}
      {open && data === null && <p>No embedding available.</p>}
      {open && data && <CodeInput className="h-96" disabled language="json" value={JSON.stringify(data, undefined, 2)} />}
    </>
  );
}
