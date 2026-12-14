locals {
  models_dir = "${path.module}/../models"
}

resource "aws_s3_bucket" "models" {
  bucket_prefix = "${var.project_name}-models-"
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "models" {
  bucket                  = aws_s3_bucket.models.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# SSE-S3 (AES256) mien phi; SSE-KMS se ton phi KMS.
resource "aws_s3_bucket_server_side_encryption_configuration" "models" {
  bucket = aws_s3_bucket.models.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_versioning" "models" {
  bucket = aws_s3_bucket.models.id
  versioning_configuration {
    status = "Enabled"
  }
}

# Ban cu cua model cung tinh vao 5 GB: chi giu 3 ban cu gan nhat.
resource "aws_s3_bucket_lifecycle_configuration" "models" {
  bucket = aws_s3_bucket.models.id

  rule {
    id     = "giu-3-ban-cu"
    status = "Enabled"
    filter {}

    noncurrent_version_expiration {
      noncurrent_days           = 30
      newer_noncurrent_versions = 3
    }

    abort_incomplete_multipart_upload {
      days_after_initiation = 1
    }
  }

  depends_on = [aws_s3_bucket_versioning.models]
}

# Upload model tu thu muc models/ (khoang 90 MB). Doi file -> apply lai -> len ban moi.
# best_model.pt cho Streamlit, best_model.onnx cho FastAPI.
resource "aws_s3_object" "models" {
  for_each = fileset(local.models_dir, "best_model.{pt,onnx}")

  bucket      = aws_s3_bucket.models.id
  key         = "models/${each.value}"
  source      = "${local.models_dir}/${each.value}"
  source_hash = filemd5("${local.models_dir}/${each.value}")

  depends_on = [aws_s3_bucket_server_side_encryption_configuration.models]
}
