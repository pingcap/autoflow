interface Captcha {
  ready (callback: () => void): void;
  execute (key: string, options: { action: string }): Promise<string>;
}

type Mode = 'v3' | 'enterprise';
type CaptchaWindow = Window & { grecaptcha?: Captcha & { enterprise?: Captcha } };
let loading: { src: string; sdk: Promise<Captcha> } | undefined;

function bounded<T> (promise: Promise<T>): Promise<T> {
  let timer: ReturnType<typeof setTimeout>;
  const timeout = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new Error('Chat verification timed out. Please retry.')), 8000);
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

function loadSdk (mode: Mode, key: string): Promise<Captcha> {
  const file = mode === 'enterprise' ? 'enterprise.js' : 'api.js';
  const src = `https://www.google.com/recaptcha/${file}?render=${encodeURIComponent(key)}`;
  if (loading) {
    if (loading.src !== src) throw new Error('Chat verification settings changed. Reload the page.');
    return loading.sdk;
  }
  const script = document.createElement('script');
  script.async = true;
  script.src = src;
  script.referrerPolicy = 'strict-origin';
  const sdk = bounded(new Promise<Captcha>((resolve, reject) => {
    script.onload = () => {
      const root = (window as CaptchaWindow).grecaptcha;
      const api = mode === 'enterprise' ? root?.enterprise : root;
      if (!api?.ready || !api.execute) return reject(new Error('Chat verification unavailable.'));
      api.ready(() => resolve(api));
    };
    script.onerror = () => reject(new Error('Chat verification could not load. Please retry.'));
    document.head.appendChild(script);
  })).catch(error => {
    script.remove();
    loading = undefined;
    throw error;
  });
  loading = { src, sdk };
  return sdk;
}

export async function chatChallengeHeaders (url: string, headers: Headers, signal?: AbortSignal): Promise<Headers> {
  if (headers.get('X-Recaptcha-Token')) return headers;
  const response = await fetch(url, { headers, credentials: 'include', cache: 'no-store', signal });
  if (!response.ok) throw new Error('Could not check chat verification settings. Please retry.');
  const config = await response.json();
  if (config?.mode === 'off') return headers;
  if (!['v3', 'enterprise'].includes(config?.mode) || typeof config?.site_key !== 'string'
    || !/^[A-Za-z0-9_-]{1,256}$/.test(config.site_key) || typeof window === 'undefined') {
    throw new Error('Chat verification requires a configured browser.');
  }
  const api = await loadSdk(config.mode, config.site_key);
  const token = await bounded(api.execute(config.site_key, { action: 'chat' }));
  if (!token) throw new Error('Chat verification failed. Please retry.');
  headers.set('X-Recaptcha-Token', token);
  return headers;
}
