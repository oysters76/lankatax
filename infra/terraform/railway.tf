resource "random_password" "postgres" {
  length      = 32
  special     = false
  min_lower   = 1
  min_upper   = 1
  min_numeric = 1
}

resource "random_password" "api_auth_secret" {
  length  = 64
  special = false
}

# Shared by the Vercel server and the API: proves an ask came through the web
# app, which then names the visitor's address for per-client rate limits.
resource "random_password" "ask_proxy_secret" {
  length  = 64
  special = false
}

resource "railway_project" "lankatax" {
  name         = var.railway_project_name
  workspace_id = var.railway_workspace_id

  default_environment = {
    name = "production"
  }
}

locals {
  environment_id = railway_project.lankatax.default_environment.id

  # Railway resolves ${{service.VAR}} server-side. The service is named
  # "postgres" below, so the namespace is fixed.
  postgres_private_host = "$${{postgres.RAILWAY_PRIVATE_DOMAIN}}"

  optional_common_env = merge(
    var.deepseek_api_key != "" ? { DEEPSEEK_API_KEY = var.deepseek_api_key } : {},
    var.hatchet_dashboard_url != "" ? { HATCHET_DASHBOARD_URL = var.hatchet_dashboard_url } : {},
    var.hatchet_dashboard_tenant != "" ? { HATCHET_DASHBOARD_TENANT = var.hatchet_dashboard_tenant } : {},
  )

  common_env = merge(
    {
      # Database
      POSTGRES_DB_NAME  = var.postgres_db_name
      POSTGRES_USER     = var.postgres_user
      POSTGRES_PASSWORD = random_password.postgres.result
      POSTGRES_HOST     = local.postgres_private_host
      POSTGRES_PORT     = "5432"

      # LLM providers
      OPENAI_API_KEY = var.openai_api_key
      GOOGLE_API_KEY = var.google_api_key
      GROQ_API_KEY   = var.groq_api_key

      # Prompts and observability
      LANKATAX_PROMPT_SOURCE = "local"
      LANGSMITH_API_KEY      = var.langsmith_api_key
      LANGSMITH_PROJECT      = var.langsmith_project
      LANGSMITH_TRACING      = tostring(var.langsmith_tracing)
      LANGSMITH_ENDPOINT     = var.langsmith_endpoint

      # Hatchet Cloud (token carries the gRPC/REST endpoints)
      HATCHET_CLIENT_TOKEN = var.hatchet_client_token
      HATCHET_WORKER_NAME  = var.hatchet_worker_name
      HATCHET_WORKER_SLOTS = tostring(var.hatchet_worker_slots)
    },
    local.optional_common_env,
  )

  api_env = merge(
    local.common_env,
    {
      # Railway health-checks $PORT (8080 when unset), over IPv6: pin it to
      # uvicorn's port, which listens on IPv4 and IPv6 (see start_command).
      PORT                             = "8000"
      API_AUTH_USERNAME                = var.api_auth_username
      API_AUTH_PASSWORD_HASH           = var.api_auth_password_hash
      API_AUTH_SECRET                  = random_password.api_auth_secret.result
      API_AUTH_TOKEN_EXPIRE_MINUTES    = "30"
      API_DOCS_REQUIRE_AUTH            = "true"
      ASK_LLM_PROVIDER                 = var.ask_llm_provider
      ASK_RATE_LIMIT_PER_MINUTE        = "5"
      ASK_RATE_LIMIT_PER_DAY           = "50"
      ASK_GLOBAL_RATE_LIMIT_PER_MINUTE = "60"
      ASK_GLOBAL_RATE_LIMIT_PER_DAY    = "1000"
      ASK_PROXY_SECRET                 = random_password.ask_proxy_secret.result
      ASK_REQUIRE_PROXY_SECRET         = "true"
    },
  )

  postgres_env = {
    POSTGRES_DB       = var.postgres_db_name
    POSTGRES_USER     = var.postgres_user
    POSTGRES_PASSWORD = random_password.postgres.result
    PGPORT            = "5432"
    # Subfolder of the volume: the mount root is not empty (lost+found), and
    # initdb refuses a non-empty data directory.
    PGDATA = "/var/lib/postgresql/data/pgdata"
  }
}

# --- Database --------------------------------------------------------------

resource "railway_service" "postgres" {
  name         = "postgres"
  project_id   = railway_project.lankatax.id
  source_image = "pgvector/pgvector:pg16"
  # The volume is 500 MB. wal_level=minimal (no replicas) skips WAL for bulk
  # loads that truncate and refill a table in one transaction, and the WAL size
  # caps keep log files small. docker-entrypoint.sh still initialises an empty
  # volume whether Railway keeps or replaces the image entrypoint.
  start_command       = "docker-entrypoint.sh postgres -c wal_level=minimal -c max_wal_senders=0 -c max_wal_size=64MB -c min_wal_size=32MB"
  restart_policy_type = "ON_FAILURE"

  regions = [
    {
      region       = var.railway_region
      num_replicas = 1
    },
  ]

  volume = {
    name       = "postgres-data"
    mount_path = "/var/lib/postgresql/data"
  }
}

resource "railway_variable_collection" "postgres" {
  environment_id = local.environment_id
  service_id     = railway_service.postgres.id

  variables = [
    for name, value in local.postgres_env : {
      name  = name
      value = value
    }
  ]
}

# --- API -------------------------------------------------------------------

resource "railway_service" "api" {
  name               = "api"
  project_id         = railway_project.lankatax.id
  source_repo        = var.railway_source_repo
  source_repo_branch = var.railway_source_branch
  dockerfile_path    = "Dockerfile"
  predeploy_command  = "alembic upgrade head"
  predeploy_timeout  = 600
  # An empty host binds IPv4 and IPv6 ("::" alone is IPv6-only); sh -c keeps
  # the empty argument intact however Railway splits the command.
  start_command       = "sh -c 'exec uvicorn lankatax_ai.backend.api.asgi:app --host \"\" --port 8000 --workers 1'"
  healthcheck_path    = "/health"
  healthcheck_timeout = 120
  restart_policy_type = "ON_FAILURE"

  regions = [
    {
      region       = var.railway_region
      num_replicas = 1
    },
  ]
}

resource "railway_service_domain" "api" {
  subdomain      = var.railway_api_subdomain
  environment_id = local.environment_id
  service_id     = railway_service.api.id
  target_port    = 8000
}

resource "railway_variable_collection" "api" {
  environment_id = local.environment_id
  service_id     = railway_service.api.id

  # Configure the database before the services that connect to it.
  depends_on = [railway_variable_collection.postgres]

  variables = [
    for name, value in local.api_env : {
      name  = name
      value = value
    }
  ]
}

# --- Workers ---------------------------------------------------------------

resource "railway_service" "worker_pipeline" {
  name                = "worker-pipeline"
  project_id          = railway_project.lankatax.id
  source_repo         = var.railway_source_repo
  source_repo_branch  = var.railway_source_branch
  dockerfile_path     = "Dockerfile"
  start_command       = "python -m lankatax_ai.backend.jobs.worker_pipeline"
  restart_policy_type = "ON_FAILURE"

  regions = [
    {
      region       = var.railway_region
      num_replicas = 1
    },
  ]
}

resource "railway_variable_collection" "worker_pipeline" {
  environment_id = local.environment_id
  service_id     = railway_service.worker_pipeline.id

  # Configure the database before the services that connect to it.
  depends_on = [railway_variable_collection.postgres]

  variables = [
    for name, value in local.common_env : {
      name  = name
      value = value
    }
  ]
}

resource "railway_service" "worker_maintenance" {
  name                = "worker-maintenance"
  project_id          = railway_project.lankatax.id
  source_repo         = var.railway_source_repo
  source_repo_branch  = var.railway_source_branch
  dockerfile_path     = "Dockerfile"
  start_command       = "python -m lankatax_ai.backend.jobs.worker_maintenance"
  restart_policy_type = "ON_FAILURE"

  regions = [
    {
      region       = var.railway_region
      num_replicas = 1
    },
  ]
}

resource "railway_variable_collection" "worker_maintenance" {
  environment_id = local.environment_id
  service_id     = railway_service.worker_maintenance.id

  # Configure the database before the services that connect to it.
  depends_on = [railway_variable_collection.postgres]

  variables = [
    for name, value in local.common_env : {
      name  = name
      value = value
    }
  ]
}

# Temporary public access to Postgres, for maintenance such as loading a dump:
#   terraform apply -var postgres_tcp_proxy=true    # open
#   terraform apply                                 # close again
resource "railway_tcp_proxy" "postgres" {
  count            = var.postgres_tcp_proxy ? 1 : 0
  environment_id   = local.environment_id
  service_id       = railway_service.postgres.id
  application_port = 5432
}
