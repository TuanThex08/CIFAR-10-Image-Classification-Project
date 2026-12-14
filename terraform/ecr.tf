resource "aws_ecr_repository" "app" {
  name                 = var.project_name
  image_tag_mutability = "MUTABLE"
  force_delete         = true

  # Basic scanning: mien phi
  image_scanning_configuration {
    scan_on_push = true
  }
}

# Free tier ECR: 500 MB. Image CPU-only khoang 350-400 MB nen chi giu 1 image.
resource "aws_ecr_lifecycle_policy" "app" {
  repository = aws_ecr_repository.app.name

  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Chi giu 1 image moi nhat (free tier 500 MB)"
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = 1
      }
      action = { type = "expire" }
    }]
  })
}
