'use client';

import { SourcePreview } from './source-preview';

export function ConfigViewer ({ value }: { value: unknown }) {
  let text: string;
  try {
    text = JSON.stringify(value, undefined, 2) ?? '';
  } catch {
    text = '/// FAILED TO STRINGIFY JSON';
  }
  return <div className="block p-2 rounded bg-accent"><SourcePreview language="json" value={text} /></div>;
}
