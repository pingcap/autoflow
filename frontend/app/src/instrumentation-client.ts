import { z } from 'zod';

// Select the CSP-compatible parser before the app and its widget read schemas.
z.config({ jitless: true });
