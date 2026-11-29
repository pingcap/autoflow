'use client';

import { SourcePreview } from '@/components/source-preview';

export function HtmlViewer ({ value }: { value: string }) {
  return <SourcePreview value={value} language="xml" />;
}
