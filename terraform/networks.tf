# Dung default VPC: khong tao NAT Gateway / ALB (deu ton phi theo gio).
data "aws_vpc" "default" {
  default = true
}

resource "aws_security_group" "app" {
  name        = "${var.project_name}-sg"
  description = "Cho phep truy cap Streamlit va FastAPI"
  vpc_id      = data.aws_vpc.default.id

  ingress {
    description = "Streamlit"
    from_port   = var.app_port
    to_port     = var.app_port
    protocol    = "tcp"
    cidr_blocks = [var.allowed_cidr]
  }

  dynamic "ingress" {
    for_each = var.enable_api ? [1] : []
    content {
      description = "FastAPI"
      from_port   = var.api_port
      to_port     = var.api_port
      protocol    = "tcp"
      cidr_blocks = [var.allowed_cidr]
    }
  }

  # Khong mo port 22: vao may bang SSM Session Manager (mien phi)

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}
