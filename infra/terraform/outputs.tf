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

output "ask_proxy_secret" {
  description = "API ASK_PROXY_SECRET. Set it as EVAL_PROXY_SECRET to run the eval against production: terraform output -raw ask_proxy_secret"
  value       = random_password.ask_proxy_secret.result
  sensitive   = true
}

output "postgres_public_address" {
  description = "host:port of the Postgres TCP proxy while postgres_tcp_proxy is true."
  value       = var.postgres_tcp_proxy ? "${railway_tcp_proxy.postgres[0].domain}:${railway_tcp_proxy.postgres[0].proxy_port}" : null
}

output "vercel_project_id" {
  description = "Vercel project id."
  value       = vercel_project.frontend.id
}

output "vercel_frontend_url" {
  description = "Expected default Vercel production URL. Vercel adds a suffix when the project name is already taken; check the Vercel dashboard."
  value       = "https://${vercel_project.frontend.name}.vercel.app"
}
