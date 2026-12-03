'use client';

import { SourcePreview } from './source-preview';

export function PythonViewer ({ value }: { value: string }) {
  return <SourcePreview language="python" value={value} />;
}
