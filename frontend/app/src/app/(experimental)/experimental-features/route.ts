import { experimentalFeatures } from '@/experimental/experimental-features';
import { NextResponse } from 'next/server';

function trustedWidgetOrigin (origin: string, configured: string): boolean {
  if (!configured.trim()) return false;
  try {
    const entries: unknown = configured.trimStart().startsWith('[')
      ? JSON.parse(configured)
      : configured.split(',').map(entry => entry.trim()).filter(Boolean);
    if (!Array.isArray(entries)) return false;
    const origins = new Set<string>();
    for (const entry of entries) {
      // Accept exact HTTP(S) authorities and an optional trailing slash.
      if (typeof entry !== 'string' || !/^https?:\/\/[^/?#@*\\\s]+\/?$/i.test(entry)) return false;
      origins.add(new URL(entry).origin);
    }
    return origins.has(origin);
  } catch {
    return false;
  }
}

export function GET (request: Request) {
  const headers = new Headers({ Vary: 'Origin', 'Cache-Control': 'private, no-store' });
  const origin = request.headers.get('Origin');
  if (origin && trustedWidgetOrigin(origin, process.env.BACKEND_CORS_ORIGINS ?? '')) {
    headers.set('Access-Control-Allow-Origin', origin);
    headers.set('Access-Control-Allow-Methods', 'GET');
  }
  return NextResponse.json(experimentalFeatures(), { headers });
}

export const dynamic = 'force-dynamic';
