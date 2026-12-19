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
  comment    = "Railway API origin used by the Next.js rewrite proxy."
}

resource "vercel_project_domain" "frontend" {
  count      = var.vercel_custom_domain != "" ? 1 : 0
  project_id = vercel_project.frontend.id
  domain     = var.vercel_custom_domain
}
