import { jest } from '@jest/globals';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { SWRConfig } from 'swr';

const createBase = jest.fn(async (name: string) => ({ id: 8, name }));
const list = jest.fn(async () => ({ pages: 1, items: [{ id: 3, name: 'Existing' }] }));
const upload = jest.fn(async (_files: File[]) => [{ id: 27, name: 'notes.txt' }]);
const attach = jest.fn(async (_id: number, _source: unknown) => ({ id: 19 }));
jest.unstable_mockModule('../../../api/knowledge-base', () => ({ createFileKnowledgeBase: createBase, listKnowledgeBases: list }));
jest.unstable_mockModule('../../../api/datasources', () => ({ uploadFiles: upload, createDatasource: attach }));
jest.unstable_mockModule('next/navigation', () => ({ useSearchParams: () => new URLSearchParams('type=web_sitemap') }));
const { KnowledgeBaseImports } = await import('./imports');

test('creates a knowledge base, uploads a file, and attaches it to the selected base', async () => {
  const { container } = render(<SWRConfig value={{ provider: () => new Map(), shouldRetryOnError: false }}>
    <KnowledgeBaseImports userId="operator" />
  </SWRConfig>);
  await screen.findByRole('option', { name: 'Existing' });
  const name = screen.getByRole('textbox', { name: 'New knowledge base name' });
  fireEvent.change(name, { target: { value: '  Handbook  ' } });
  fireEvent.submit(name.closest('form')!);
  await screen.findByRole('option', { name: 'Handbook' });
  expect(createBase).toHaveBeenCalledWith('Handbook');
  const select = screen.getByRole<HTMLSelectElement>('combobox', { name: 'Import files into' });
  expect(select.value).toEqual('8');
  expect(screen.queryByText('Web Sitemap')).toBeNull();

  const file = new File(['notes'], 'notes.txt', { type: 'text/plain' });
  const input = container.querySelector<HTMLInputElement>('input[type=file]')!;
  fireEvent.change(input, { target: { files: [file] } });
  const source = screen.getByRole('textbox', { name: /Datasource Name/ });
  fireEvent.change(source, { target: { value: 'Notes' } });
  fireEvent.submit(source.closest('form')!);
  await waitFor(() => expect(attach).toHaveBeenCalledWith(8, {
    name: 'Notes', data_source_type: 'file', config: [{ file_id: 27, file_name: 'notes.txt' }],
  }));
  expect(upload).toHaveBeenCalledWith([file]);
  await screen.findByText('Files submitted for indexing.');
});
