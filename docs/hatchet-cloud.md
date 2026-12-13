# Hatchet Cloud setup

Hatchet Cloud schedules and queues runs; the `worker_pipeline` process executes
them. A token alone does not run work. The API and every worker need the same
token, and at least one pipeline worker must stay online for queued runs and
cron schedules to fire.

## 1. Read the token's addresses

A Cloud token is a JWT that carries the REST/gRPC addresses and the tenant id.
With the repository environment:

```bash
uv run python -c "
from hatchet_sdk.token import get_addresses_from_jwt, get_tenant_id_from_jwt
import os
token = os.environ['HATCHET_CLIENT_TOKEN']
print('tenant :', get_tenant_id_from_jwt(token))
print('rest   :', get_addresses_from_jwt(token)[0])
print('grpc   :', get_addresses_from_jwt(token)[1])
"
```

## 2. Host-run API and workers

Set only the token in `.env`. Leave these unset so the SDK derives them from
the token; local values such as `localhost:7077` are the most common reason a
Cloud worker fails to connect:

```bash
HATCHET_CLIENT_TOKEN=<cloud-token>

# Unset for Hatchet Cloud:
# HATCHET_CLIENT_HOST_PORT=...
# HATCHET_CLIENT_SERVER_URL=...
# HATCHET_CLIENT_TLS_STRATEGY=...
```

Dashboard links in `GET /api/v1/jobs/{run_id}` are derived from the token when
`HATCHET_DASHBOARD_URL` and `HATCHET_DASHBOARD_TENANT` are both unset. Set both
only to override the token's values (for example, a self-hosted UI).

Then:

```bash
uv run alembic upgrade head
uv run python -m lankatax_ai.backend.jobs.worker_pipeline
```

In another terminal:

```bash
uv run uvicorn lankatax_ai.backend.api.asgi:app --host 0.0.0.0 --port 8000
```

## 3. Docker Compose against Cloud

The application containers default to the local `hatchet-lite` service. For
Cloud, populate all three variables in `.env` before starting the `app`
profile, using the values printed above:

```bash
HATCHET_CLIENT_SERVER_URL=https://<rest-host>
HATCHET_CLIENT_HOST_PORT=<grpc-host>:443
HATCHET_CLIENT_TLS_STRATEGY=tls
```

```bash
docker compose --profile app up --build
```

If an existing `.env` still uses the old `HATCHET_DOCKER_*` names, rename them
to the corresponding `HATCHET_CLIENT_*` names. Do not start the `local-hatchet`
profile for a Cloud deployment.

## 4. Verify the worker

Startup should log a worker named `lankatax-worker-pipeline` and the Cloud
dashboard should show it under the token's tenant with these workflows:

- `pipeline.refresh`
- `scrape.registry`
- `ingest.pending`
- `ingest.document`
- `cache.expire`

Use a cache-expiry job as the first round-trip test; it does not touch IRD:

```bash
TOKEN=$(curl -s -X POST http://localhost:8000/api/v1/auth/token \
  -d "username=$API_AUTH_USERNAME&password=<plain-password>" \
  | jq -r .access_token)

curl -s -X POST http://localhost:8000/api/v1/jobs \
  -H "Authorization: Bearer $TOKEN" \
  -H 'content-type: application/json' \
  -d '{"type":"cache.expire","params":{}}'
```

Then poll `GET /api/v1/jobs/{run_id}`. A run that stays `queued` means no
worker is connected to that tenant. Only after this succeeds should you run
`lankatax scrape` and `lankatax ingest`.

## 5. Scheduled runs

The pipeline worker registers the refresh and cache-expire crons on startup:

| Setting | Default |
| --- | --- |
| `JOB_REFRESH_CRON` | `0 2 * * *` UTC |
| `JOB_CACHE_EXPIRE_CRON` | `0 3 * * *` UTC |

`JOB_EVAL_CRON` is reserved for the evaluation workflow and is not registered
yet. Keep the worker running 24/7; restart it after changing a cron value so
the schedule is re-registered.

## 6. Troubleshooting

If the worker connects but REST-backed endpoints such as `POST /api/v1/jobs`
hang, check the host's IPv6 route. The Hatchet SDK's REST client can prefer the
shard's AAAA record; a broken IPv6 path stalls with no request timeout, while
IPv4 works. Fix IPv6 connectivity or prefer IPv4 on that host.

## 7. Production notes

- Run the worker as a long-lived service with a restart policy, no public
  port, and outbound HTTPS only.
- One worker replica is enough for the portfolio deployment. More replicas are
  supported but each adds its own database connection pool and task slots.
- Use separate Cloud tenants/tokens and `HATCHET_WORKER_NAME` prefixes for
  staging and production.
- `worker_maintenance` currently registers only `cache.expire`, which
  `worker_pipeline` also registers. Run only the pipeline worker unless the
  workflows are split deliberately.
