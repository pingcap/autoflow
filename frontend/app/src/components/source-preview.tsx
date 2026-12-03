'use client';

import './code-theme.scss';
import json from 'highlight.js/lib/languages/json';
import python from 'highlight.js/lib/languages/python';
import markdown from 'highlight.js/lib/languages/markdown';
import xml from 'highlight.js/lib/languages/xml';
import { useMemo } from 'react';
import { Fragment, jsx, jsxs } from 'react/jsx-runtime';
import rehypeHighlight from 'rehype-highlight';
import rehypeReact from 'rehype-react';
import { unified } from 'unified';

const highlighter = unified()
  .use(rehypeHighlight, { languages: { markdown, xml, json, python } })
  .use(rehypeReact, { Fragment, jsx, jsxs })
  .freeze();
const textClass = 'whitespace-pre-wrap text-xs font-mono';

export function SourcePreview ({ value, language }: { value: string, language: 'markdown' | 'xml' | 'json' | 'python' }) {
  return useMemo(() => {
    // Large documents stay readable without a synchronous full-document highlighting pass.
    if (value.length <= 100_000) {
      try {
        const tree = highlighter.runSync({
          type: 'root',
          children: [{
            type: 'element', tagName: 'pre', properties: { className: textClass.split(' ') },
            children: [{
              type: 'element', tagName: 'code', properties: { className: ['language-' + language] },
              children: [{ type: 'text', value }],
            }],
          }],
        });
        return highlighter.stringify(tree);
      } catch {
        // Keep the original source visible if the grammar cannot highlight it.
      }
    }
    return <pre className={textClass}><code>{value}</code></pre>;
  }, [language, value]);
}
