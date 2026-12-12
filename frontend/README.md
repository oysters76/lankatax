# LankaTax web

Next.js chat UI for the LankaTax API. The browser only talks to this origin: `next.config.ts` rewrites `/api/v1/*` to the API server, so there is no CORS setup and no API URL in client code.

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
| `LANKATAX_API_URL` | `http://127.0.0.1:8000` | API origin for the rewrite. Resolved at `next build`, so it is baked into the image; pass it as a Docker build arg (`docker-compose.yml` uses `http://api:8000`). |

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
