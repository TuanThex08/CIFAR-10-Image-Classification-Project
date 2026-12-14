# Amazon Linux 2023 moi nhat (co san aws cli va SSM agent)
data "aws_ssm_parameter" "al2023" {
  name = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
}

# Danh sach loai instance free-tier-eligible cua region nay, dung de chan cau hinh ton phi
data "aws_ec2_instance_types" "free_tier" {
  filter {
    name   = "free-tier-eligible"
    values = ["true"]
  }
}

resource "aws_instance" "app" {
  ami                         = data.aws_ssm_parameter.al2023.value
  instance_type               = var.instance_type
  vpc_security_group_ids      = [aws_security_group.app.id]
  iam_instance_profile        = aws_iam_instance_profile.ec2.name
  associate_public_ip_address = true  # dung IP public tu cap, KHONG dung Elastic IP
  monitoring                  = false # detailed monitoring ton phi

  # t3 mac dinh la "unlimited": CPU vuot muc se bi tinh tien. "standard" thi chi cham lai.
  credit_specification {
    cpu_credits = "standard"
  }

  # IMDSv2
  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 1
  }

  # Free tier: 30 GB EBS gp2/gp3. gp3 o muc 3000 IOPS / 125 MB/s mac dinh khong ton them.
  root_block_device {
    volume_type           = "gp3"
    volume_size           = var.root_volume_size
    encrypted             = true
    delete_on_termination = true
  }

  # replace(): neu Git doi file sang CRLF thi bash tren Linux van chay duoc
  user_data = replace(templatefile("${path.module}/user_data.sh.tftpl", {
    region     = var.aws_region
    bucket     = aws_s3_bucket.models.bucket
    registry   = split("/", aws_ecr_repository.app.repository_url)[0]
    image      = "${aws_ecr_repository.app.repository_url}:latest"
    app_port   = var.app_port
    api_port   = var.api_port
    enable_api = var.enable_api
  }), "\r\n", "\n")
  user_data_replace_on_change = true

  tags = {
    Name = "${var.project_name}-ec2"
  }

  lifecycle {
    # AMI moi ra hang tuan: khong tu dong thay instance moi lan apply
    ignore_changes = [ami]

    precondition {
      condition     = contains(data.aws_ec2_instance_types.free_tier.instance_types, var.instance_type)
      error_message = "instance_type = ${var.instance_type} khong thuoc free tier o ${var.aws_region}. Cac loai hop le: ${join(", ", sort(data.aws_ec2_instance_types.free_tier.instance_types))}."
    }
  }

  # Model phai co tren S3 truoc khi EC2 khoi dong va tai ve
  depends_on = [aws_s3_object.models, aws_iam_role_policy.app]
}
