import { jest } from '@jest/globals';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import type { StringSettingItem } from '@/api/site-settings';
import { ServerError } from '@/lib/request';

const save = jest.fn<(name: string, value: string) => Promise<void>>();
jest.unstable_mockModule('../../api/site-settings', () => ({ updateSiteSetting: save }));
jest.unstable_mockModule('next/navigation', () => ({ useRouter: () => ({ refresh: jest.fn() }) }));
const { SettingsField } = await import('./SettingsField');
const item: StringSettingItem = {
  name: 'custom_js_button_label', value: 'Old label', default: 'Old label',
  group: 'custom_js', description: 'Widget label', data_type: 'str', client: true,
};
afterEach(() => { cleanup(); jest.clearAllMocks(); });

test('a stale login keeps the pending edit until the administrator explicitly saves it again', async () => {
  const response = { status: 403, headers: { get: (name: string) => name === 'X-Autoflow-Reauthentication' ? 'required' : null } } as unknown as Response;
  save.mockRejectedValueOnce(new ServerError(response, 'Sign in again.')).mockResolvedValueOnce();
  render(<SettingsField name={item.name} item={item} />);
  const input = screen.getByRole('textbox') as HTMLInputElement;
  fireEvent.change(input, { target: { value: 'New label' } });
  fireEvent.click(screen.getByRole('button', { name: 'Save' }));
  const link = await screen.findByRole('link', { name: /Sign in again/ });
  expect(link.getAttribute('href')).toBe('/auth/login');
  expect(link.getAttribute('target')).toBe('_blank');
  expect(input.value).toBe('New label');
  expect(save).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByRole('button', { name: 'Save' }));
  await waitFor(() => expect(save).toHaveBeenCalledTimes(2));
  expect(save).toHaveBeenLastCalledWith(item.name, 'New label');
  await waitFor(() => expect(screen.queryByRole('link')).toBeNull());
});
