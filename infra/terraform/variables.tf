# --- Railway ---------------------------------------------------------------

variable "railway_token" {
  description = "Railway account/workspace API token."
  type        = string
  sensitive   = true
}

variable "railway_workspace_id" {
  description = "Railway workspace id. Required only when the token can access multiple workspaces."
  type        = string
  default     = null
  nullable    = true
}

variable "railway_project_name" {
  description = "Railway project name."
  type        = string
  default     = "lankatax"
}

variable "railway_source_repo" {
  description = "GitHub repository Railway builds the API and workers from (owner/repo)."
  type        = string
  default     = "oysters76/lankatax"
}

variable "railway_source_branch" {
  description = "Git branch Railway deploys."
  type        = string
  default     = "main"
}

variable "railway_region" {
  description = "Railway region for every service."
  type        = string
  default     = "asia-southeast1-eqsg3a"
}

variable "railway_api_subdomain" {
  description = "Unique Railway subdomain for the API public domain."
  type        = string
  default     = "lankatax-api"

  validation {
    condition     = can(regex("^[a-z0-9]([a-z0-9-]*[a-z0-9])?$", var.railway_api_subdomain))
    error_message = "railway_api_subdomain must use lowercase letters, digits and hyphens, and not start or end with a hyphen."
  }
}

# --- Database (Supabase) ---------------------------------------------------
# Use the Session pooler (Connect > Session pooler): Railway has no IPv6 route
# to the direct host, and the transaction pooler (6543) breaks asyncpg's
# prepared statements.

variable "postgres_host" {
  description = "Supabase session pooler host, e.g. aws-0-ap-southeast-1.pooler.supabase.com."
  type        = string
}

variable "postgres_port" {
  description = "Supabase session pooler port."
  type        = number
  default     = 5432

  validation {
    condition     = var.postgres_port != 6543
    error_message = "6543 is the transaction pooler, which breaks asyncpg's prepared statements; use the session pooler on 5432."
  }
}

variable "postgres_user" {
  description = "Supabase pooler user, postgres.<project-ref>."
  type        = string
}

variable "postgres_password" {
  description = "Supabase database password. Letters and digits only: the app puts it in a connection URL unencoded."
  type        = string
  sensitive   = true

  validation {
    condition     = can(regex("^[A-Za-z0-9]+$", var.postgres_password))
    error_message = "postgres_password must be non-empty and use only letters and digits; reset it in Supabase > Database settings."
  }
}

variable "postgres_db_name" {
  description = "Supabase database name."
  type        = string
  default     = "postgres"
}

# --- Application -----------------------------------------------------------

variable "openai_api_key" {
  description = "OpenAI API key (embeddings, answers, RAGAS)."
  type        = string
  sensitive   = true
}

variable "google_api_key" {
  description = "Google API key required by the application settings."
  type        = string
  sensitive   = true
}

variable "groq_api_key" {
  description = "Groq API key required by the application settings."
  type        = string
  sensitive   = true
}

variable "deepseek_api_key" {
  description = "Optional DeepSeek API key."
  type        = string
  sensitive   = true
  default     = ""
}

variable "langsmith_api_key" {
  description = "LangSmith API key for tracing."
  type        = string
  sensitive   = true
}

variable "langsmith_project" {
  description = "LangSmith project name."
  type        = string
  default     = "lankatax-prod"
}

variable "langsmith_tracing" {
  description = "Enable LangSmith tracing."
  type        = bool
  default     = true
}

variable "langsmith_endpoint" {
  description = "LangSmith API endpoint."
  type        = string
  default     = "https://api.smith.langchain.com"
}

variable "hatchet_client_token" {
  description = "Hatchet Cloud client token (token encodes the gRPC/REST endpoints)."
  type        = string
  sensitive   = true
}

variable "hatchet_worker_name" {
  description = "Prefix for Hatchet worker names."
  type        = string
  default     = "lankatax"
}

variable "hatchet_worker_slots" {
  description = "Concurrent workflow slots for the pipeline worker."
  type        = number
  default     = 2

  validation {
    condition     = var.hatchet_worker_slots >= 1 && var.hatchet_worker_slots <= 100 && floor(var.hatchet_worker_slots) == var.hatchet_worker_slots
    error_message = "hatchet_worker_slots must be a whole number from 1 to 100."
  }
}

variable "hatchet_dashboard_url" {
  description = "Optional Hatchet dashboard URL used to build job run links."
  type        = string
  default     = ""
}

variable "hatchet_dashboard_tenant" {
  description = "Optional Hatchet tenant id used to build job run links."
  type        = string
  default     = ""
}

variable "api_auth_username" {
  description = "Bearer-token login username."
  type        = string
  default     = "admin"
}

variable "api_auth_password_hash" {
  description = "Argon2id hash for the API login password (see .env.example for the generator command)."
  type        = string
  sensitive   = true
}

variable "ask_llm_provider" {
  description = "LLM provider used by /api/v1/ask."
  type        = string
  default     = "openai"

  validation {
    condition     = contains(["openai", "gemini", "groq", "deepseek"], var.ask_llm_provider)
    error_message = "ask_llm_provider must be one of: openai, gemini, groq, deepseek."
  }
}

# --- Vercel ----------------------------------------------------------------

variable "vercel_api_token" {
  description = "Vercel personal access token."
  type        = string
  sensitive   = true
}

variable "vercel_team" {
  description = "Vercel team slug or id. Leave null for a personal account."
  type        = string
  default     = null
  nullable    = true
}

variable "vercel_project_name" {
  description = "Vercel project name."
  type        = string
  default     = "lankatax"
}

variable "vercel_git_repo" {
  description = "GitHub repository connected to the Vercel project (owner/repo)."
  type        = string
  default     = "oysters76/lankatax"
}

variable "vercel_production_branch" {
  description = "Branch that triggers Vercel production deployments."
  type        = string
  default     = "main"
}

variable "vercel_custom_domain" {
  description = "Optional custom domain for the frontend. Empty disables it."
  type        = string
  default     = ""
}
