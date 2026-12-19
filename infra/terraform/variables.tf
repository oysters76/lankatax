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

variable "postgres_db_name" {
  description = "Postgres database name."
  type        = string
  default     = "lankatax"
}

variable "postgres_user" {
  description = "Postgres role used by the API and workers."
  type        = string
  default     = "lankatax_user"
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

variable "ask_trusted_proxies" {
  description = "Optional comma-separated proxy IPs/CIDRs whose X-Forwarded-For the API trusts for per-client rate limits. Empty leaves ASK_TRUSTED_PROXIES unset."
  type        = string
  default     = ""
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
