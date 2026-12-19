resource "vercel_project" "frontend" {
  name           = var.vercel_project_name
  framework      = "nextjs"
  root_directory = "frontend"

  git_repository = {
    type              = "github"
    repo              = var.vercel_git_repo
    production_branch = var.vercel_production_branch
  }
}

resource "vercel_project_environment_variable" "api_url" {
  project_id = vercel_project.frontend.id
  key        = "LANKATAX_API_URL"
  value      = "https://${railway_service_domain.api.domain}"
  target     = ["production", "preview", "development"]
  sensitive  = false
  comment    = "Railway API origin used by the /api/v1 route handler."
}

# Sensitive values cannot target "development"; local runs leave it unset.
resource "vercel_project_environment_variable" "proxy_secret" {
  project_id = vercel_project.frontend.id
  key        = "LANKATAX_PROXY_SECRET"
  value      = random_password.ask_proxy_secret.result
  target     = ["production", "preview"]
  sensitive  = true
  comment    = "Shared with the API (ASK_PROXY_SECRET); identifies visitors for rate limits."
}

resource "vercel_project_domain" "frontend" {
  count      = var.vercel_custom_domain != "" ? 1 : 0
  project_id = vercel_project.frontend.id
  domain     = var.vercel_custom_domain
}
