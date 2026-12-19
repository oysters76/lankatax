output "railway_project_id" {
  description = "Railway project id."
  value       = railway_project.lankatax.id
}

output "api_url" {
  description = "Public Railway API origin."
  value       = "https://${railway_service_domain.api.domain}"
}

output "railway_postgres_service_id" {
  description = "Railway Postgres service id."
  value       = railway_service.postgres.id
}

output "vercel_project_id" {
  description = "Vercel project id."
  value       = vercel_project.frontend.id
}

output "vercel_frontend_url" {
  description = "Expected default Vercel production URL. Vercel adds a suffix when the project name is already taken; check the Vercel dashboard."
  value       = "https://${vercel_project.frontend.name}.vercel.app"
}
