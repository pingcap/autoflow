import { type KnowledgeGraphDocumentChunk } from '@/api/knowledge-base';
import { DataTable } from '@/components/data-table';
import type { ColumnDef } from '@tanstack/react-table';
import { createColumnHelper } from '@tanstack/table-core';
import { DocumentChunkPages } from '@/components/knowledge-base/document-chunk-pages';

export function DocumentChunksTable ({ knowledgeBaseId, documentId }: { knowledgeBaseId: number, documentId: number }) {
  return (
    <DocumentChunkPages key={`${knowledgeBaseId}/${documentId}`} kbId={knowledgeBaseId} documentId={documentId}>
      {(page, loading) => <DataTable columns={columns} data={page?.items ?? []} loading={loading} />}
    </DocumentChunkPages>
  );
}

const columnsHelper = createColumnHelper<KnowledgeGraphDocumentChunk>();

const columns: ColumnDef<KnowledgeGraphDocumentChunk, any>[] = [
  columnsHelper.accessor('id', {}),
  columnsHelper.accessor('hash', {}),
  columnsHelper.accessor('text', {}),
];
