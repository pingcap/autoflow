/** @jest-environment node */
import { jest } from '@jest/globals';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { unified } from 'unified';
import { DocumentViewer } from './document-viewer';

const source = '<section>Sample notes</section>';

afterEach(() => jest.restoreAllMocks());

test('the initial render displays Markdown markup as source', () => {
  const html = renderToStaticMarkup(createElement(DocumentViewer, { content: source, mime: 'text/markdown' }));
  expect(html).not.toContain('<section>');
  expect(html).toContain('Sample notes');
  expect(html).toContain('&lt;');
});

test('a failed highlighter falls back to React-escaped text', () => {
  const processor = Object.getPrototypeOf(unified()) as typeof unified;
  const highlight = jest.spyOn(processor, 'runSync').mockImplementation(() => { throw new Error('highlight failed'); });
  const html = renderToStaticMarkup(createElement(DocumentViewer, { content: source, mime: 'text/markdown' }));
  expect(highlight).toHaveBeenCalledTimes(1);
  expect(html).toContain('&lt;section&gt;Sample notes&lt;/section&gt;');
});
