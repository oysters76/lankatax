# LankaTax web

Next.js chat UI for the LankaTax API. The browser only talks to this origin: the route handler in `src/app/api/v1/[...path]/route.ts` forwards `/api/v1/*` to the API server, so there is no CORS setup and no API URL in client code.

## Local development

Requires Node 20+ and the API listening on port 8000.

```bash
npm ci
LANKATAX_API_URL=http://127.0.0.1:8000 npm run dev
```

Open http://localhost:3000.

## Configuration

| Variable | Default | Notes |
| --- | --- | --- |
| `LANKATAX_API_URL` | `http://127.0.0.1:8000` | API origin the route handler forwards to. Read at request time (`docker-compose.yml` uses `http://api:8000`). |
| `LANKATAX_PROXY_SECRET` | unset | Must equal the API's `ASK_PROXY_SECRET`. When set, each request carries it plus the visitor's address (`x-real-ip`, else the first `x-forwarded-for` entry) so the API rate limits per visitor. Those headers are trustworthy on Vercel, which sets them; behind another proxy, make sure it overwrites them. Server-side only. |

## Checks

```bash
npm run lint
npx next typegen && npx tsc --noEmit
npm run build
```

`next typegen` must run before `tsc` because the generated route types are not committed.

## Docker

Built from this directory only (`context: ./frontend`), independent of the Python image:

```bash
docker build --build-arg LANKATAX_API_URL=http://api:8000 -t lankatax-web .
```

See the root `README.md` for the full stack.
