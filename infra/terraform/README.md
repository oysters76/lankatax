# Terraform infrastructure

Manages:

- Railway project with a `pgvector/pgvector:pg16` Postgres service (persistent volume), the API service, and the pipeline/maintenance Hatchet workers.
- Vercel project for `frontend/`, connected to GitHub, with `LANKATAX_API_URL` wired to the Railway API domain.
- Hatchet Cloud is not provisioned here; the API and workers receive `HATCHET_CLIENT_TOKEN` and use the endpoints encoded in the token.

## Usage

```bash
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars   # fill secrets
terraform init
terraform plan
terraform apply
```

Alternatively export credentials and set the other secrets through `TF_VAR_*` variables.

The API `predeploy_command` runs `alembic upgrade head` (which also creates the `vector` and `pg_trgm` extensions) before the new API release starts. Migrations run on the API service only, not the workers.

State is local and may contain secrets; keep `terraform.tfstate` out of git.

## Importing an existing deployment

If the Railway project, services or Vercel project already exist, import them before planning. See `terraform import` examples in the provider docs for `railway_project`, `railway_service`, `railway_variable_collection`, `railway_service_domain` and `vercel_project`. The Postgres volume (`postgres-data`) is managed by the Postgres service resource.
