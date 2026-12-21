# Phase 3: frontend foundation

## Run
1. Start the backend on http://127.0.0.1:8000.
2. In `frontend/`, run `npm ci`, then `npm run dev`.
3. Open http://localhost:5173.

| Command | Purpose |
|---|---|
| `npm test` | Frontend tests (no backend needed) |
| `npm run typecheck` | Type check only |
| `npm run build` | Type check and production build |
| `npm run preview` | Serve the production build on http://localhost:4173 |
| `npm run check:api` | Compare frontend assumptions with the running backend OpenAPI schema |

## Configuration
Vite reads these from the `frontend` directory (for example `.env.local`) or the shell, not from the root `.env`.

| Variable | Default | Meaning |
|---|---|---|
| `VITE_API_BASE_URL` | empty | Empty means same origin, so the Vite dev proxy forwards `/api`. A full URL calls the backend directly and requires backend CORS configuration. |
| `BACKEND_PROXY_TARGET` | `http://127.0.0.1:8000` | Where the dev and preview proxy forwards `/api`. |

Both are optional. Never put secrets in a `VITE_` variable: it is shipped to the browser.

## API contract
- Register: JSON `{ name, email, password }`.
- Name: 1 to 100 characters after trimming.
- Password: 8 to 128 characters, with at least one letter and one number.
- Login: JSON `{ email, password }`.
- Login response: `{ access_token, token_type, expires_in }`.
- Current user: `Authorization: Bearer <token>`, returns `id`, `name`, `email`, `is_active`, and `created_at`.

## Session security
The token is stored in `sessionStorage`. It is cleared on log out and when the tab closes, but scripts running on the page can read it. This is not equivalent to an httpOnly cookie.
Log out removes the browser's token; it does not revoke the token on the server.

## Scope
This file covers the Phase 3 foundation: accounts, sessions and configuration. Upload, history, playback, analysis results, the homepage sections (`src/components/HomeSections.tsx`) and the FAQ (`src/components/Faq.tsx`) were added later. The homepage and FAQ describe backend behaviour, so check them when that behaviour changes; see the [main README](../README.md). Deployment is not implemented.
