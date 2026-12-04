'use client';

import { createFileKnowledgeBase, listKnowledgeBases } from '@/api/knowledge-base';
import { CreateDatasourceForm } from '@/components/datasource/create-datasource-form';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { listAllHelper } from '@/lib/request';
import { isServerError } from '@/lib/request/errors';
import { type FormEvent, useState } from 'react';
import useSWR from 'swr';

export function KnowledgeBaseImports ({ userId }: { userId: string }) {
  const { data, error, isLoading, mutate } = useSWR(['knowledge-base-imports', userId], () => listAllHelper(listKnowledgeBases, 'id'));
  const [selected, setSelected] = useState<number>();
  const [name, setName] = useState('');
  const [creating, setCreating] = useState(false);
  const [message, setMessage] = useState('');
  const current = data?.find(kb => kb.id === selected) ?? data?.[0];

  async function create (event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (creating || !name.trim()) return;
    setCreating(true);
    setMessage('');
    try {
      const kb = await createFileKnowledgeBase(name.trim());
      setName('');
      setSelected(kb.id);
      await mutate(previous => [kb, ...(previous ?? []).filter(item => item.id !== kb.id)], { revalidate: false });
    } catch (error) {
      if (isServerError(error, 409)) {
        setMessage(error.message);
        setName('');
      } else {
        setMessage('Could not confirm creation. Check the knowledge base list before retrying.');
      }
      await mutate();
    } finally {
      setCreating(false);
    }
  }

  return (
    <section className="max-w-screen-sm space-y-6">
      <h1 className="text-2xl font-semibold">Knowledge Base Imports</h1>
      <form onSubmit={create} className="space-y-2">
        <Label htmlFor="new-kb-name">New knowledge base name</Label>
        <div className="flex gap-2">
          <Input id="new-kb-name" maxLength={255} value={name} onChange={event => setName(event.target.value)} required />
          <Button type="submit" disabled={creating || !name.trim()}>Create</Button>
        </div>
      </form>
      {isLoading && <p role="status">Loading knowledge bases…</p>}
      {error && <p role="alert">Could not load knowledge bases.</p>}
      {current && (
        <div className="space-y-4">
          <Label htmlFor="import-kb">Import files into</Label>
          <select id="import-kb" className="block w-full rounded-md border bg-background p-2" value={current.id} onChange={event => { setSelected(Number(event.target.value)); setMessage(''); }}>
            {data?.map(kb => <option key={kb.id} value={kb.id}>{kb.name}</option>)}
          </select>
          <CreateDatasourceForm key={current.id} knowledgeBaseId={current.id} filesOnly onCreated={() => setMessage('Files submitted for indexing.')} />
        </div>
      )}
      {message && <p role="status">{message}</p>}
    </section>
  );
}
