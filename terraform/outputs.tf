# IP public thay doi moi lan stop/start EC2 (khong dung Elastic IP de tranh phi): xem lai bang `terraform output`.
output "app_url" {
  description = "Dia chi Streamlit"
  value       = "http://${aws_instance.app.public_ip}:${var.app_port}"
}

output "api_docs_url" {
  description = "Swagger UI cua FastAPI"
  value       = var.enable_api ? "http://${aws_instance.app.public_ip}:${var.api_port}/docs" : null
}

output "instance_id" {
  value = aws_instance.app.id
}

output "ecr_repository_url" {
  description = "Dung cho docker tag / docker push"
  value       = aws_ecr_repository.app.repository_url
}

output "models_bucket" {
  value = aws_s3_bucket.models.bucket
}

output "ssm_connect_command" {
  description = "Vao EC2 khong can SSH (can cai session-manager-plugin)"
  value       = "aws ssm start-session --target ${aws_instance.app.id} --region ${var.aws_region}"
}

output "redeploy_command" {
  description = "Keo image/model moi va chay lai container"
  value       = "aws ssm send-command --instance-ids ${aws_instance.app.id} --document-name AWS-RunShellScript --parameters commands=/opt/app/deploy.sh --region ${var.aws_region}"
}
