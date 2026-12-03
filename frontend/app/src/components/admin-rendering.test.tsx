/** @jest-environment-options {"customExportConditions":["node","node-addons"]} */
import { render } from '@testing-library/react';
import { renderToStaticMarkup } from 'react-dom/server';
import { ConfigViewer } from './config-viewer';
import { PythonViewer } from './py-viewer';
import { SourcePreview } from './source-preview';
import { ChartStyle } from './ui/chart';
import { prepareTrendChart } from './charts/TrendsChart';

test('renders diagnostics and JSON as text during server render and updates', () => {
  const sample = '<em>fixture & note</em>';
  const wrap = (value: string) => <><PythonViewer value={value} /><ConfigViewer value={{ note: value }} /></>;
  const root = document.createElement('div');
  root.innerHTML = renderToStaticMarkup(wrap(sample));
  expect(root.querySelector('em')).toBeNull();
  expect(root.querySelectorAll('pre')[0].textContent).toBe(sample);
  expect(JSON.parse(root.querySelectorAll('pre')[1].textContent!)).toEqual({ note: sample });
  const preview = render(wrap(sample));
  preview.rerender(wrap('<strong>updated</strong>'));
  expect(preview.container.querySelector('strong')).toBeNull();
  expect(preview.container.querySelectorAll('pre')[0].textContent).toBe('<strong>updated</strong>');
  preview.rerender(<ConfigViewer value={undefined} />);
  expect(preview.container.textContent).toBe('');
});

test.each(['markdown', 'xml'] as const)('shows %s source as literal text on the server and after updates', language => {
  const first = '<em>Release & review</em>';
  const updated = '<strong>Second revision</strong>';
  const html = renderToStaticMarkup(<SourcePreview language={language} value={first} />);
  const root = document.createElement('div');
  root.innerHTML = html;
  expect(root.textContent).toBe(first);
  expect(root.querySelector('em')).toBeNull();
  expect(root.querySelector('code span')).not.toBeNull();

  const preview = render(<SourcePreview language={language} value={first} />);
  preview.rerender(<SourcePreview language={language} value={updated} />);
  expect(preview.container.textContent).toBe(updated);
  expect(preview.container.querySelector('strong')).toBeNull();
  preview.rerender(<SourcePreview language={language} value="" />);
  expect(preview.container.textContent).toBe('');
});

test('keeps a long source complete in the plain-text fallback', () => {
  const source = '<p>Reference & notes</p>\n'.repeat(5000);
  const preview = render(<SourcePreview language="xml" value={source} />);
  expect(preview.container.textContent).toBe(source);
  expect(preview.container.querySelector('code span, code p')).toBeNull();
});

test('trends use internal series IDs while preserving origin labels, values and missing dates', () => {
  const date = new Date(2026, 0, 12);
  const end = new Date(2026, 0, 13);
  const one = 'https://docs.example.test:8443';
  const two = 'Docs & Support';
  const data = {start_date: date, end_date: end, values: [{date, [one]: 3, [two]: 0}]};
  const config = {[one]: {label: one, color: '#abc'}, [two]: {label: two, color: 'hsl(var(--chart-2))'}};
  const {series, chartConfig, chartData} = prepareTrendChart(data, [one, two], config);
  expect(series.map(x => x.id)).toEqual(['series-0', 'series-1']);
  expect(chartData).toEqual([
    {date: '2026-01-12', 'series-0': 3, 'series-1': 0},
    {date: '2026-01-13', 'series-0': undefined, 'series-1': undefined},
  ]);
  expect(chartConfig['series-0'].label).toBe(one);
  expect(chartConfig['series-1'].label).toBe(two);
  const style = renderToStaticMarkup(<ChartStyle config={chartConfig} id="chart-source" />);
  expect(style).toContain('--color-series-1: hsl(var(--chart-2))');
  expect(style).not.toContain(one);
  expect(style).not.toContain(two);
});

test('keeps light and dark colors while omitting non-token identifiers and malformed colors', () => {
  const config = {
    user: {theme: {light: '#fff', dark: 'rgb(22, 23, 24)'}},
    'Example & Partners': {color: 'green'},
    unused: {color: 'blue; green'},
  };
  const output = renderToStaticMarkup(<ChartStyle id="chart-fixture" config={config} />);
  expect(output).toContain('--color-user: #fff');
  expect(output).toContain('--color-user: rgb(22, 23, 24)');
  expect(output).not.toContain('Partners');
  expect(output).not.toContain('--color-unused');
  expect(renderToStaticMarkup(<ChartStyle id="chart with spaces" config={config} />)).toBe('');
});
