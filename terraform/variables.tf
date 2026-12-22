variable "aws_region" {
  description = "Region AWS (Singapore)"
  type        = string
  default     = "ap-southeast-2"
}

variable "project_name" {
  description = "Tien to dat ten cho moi tai nguyen (chu thuong - gach ngang)"
  type        = string
  default     = "cifar10-app"
}

# t3.small: 2 vCPU, 2 GB RAM (~0.0264 USD/gio o ap-southeast-2), du cho ~5 nguoi dung.
# t3.micro (1 GB) phai dung swap vi 2 container can ~1,1-1,3 GB -> cham.
# ec2.tf kiem tra lai bang danh sach free-tier-eligible cua chinh region nay.
variable "instance_type" {
  description = "Loai EC2, bat buoc thuoc free tier"
  type        = string
  default     = "t3.small"
}

# Free tier: 30 GB EBS. Swap 2GB + Docker image + OS can khoang 10-12 GB.
variable "root_volume_size" {
  description = "Dung luong o goc (GB), toi da 30 de nam trong free tier"
  type        = number
  default     = 20

  validation {
    condition     = var.root_volume_size >= 8 && var.root_volume_size <= 30
    error_message = "root_volume_size phai trong khoang 8-30 GB (free tier chi co 30 GB EBS)."
  }
}

variable "app_port" {
  description = "Port public cua Streamlit"
  type        = number
  default     = 8501
}

variable "enable_api" {
  description = "Chay them container FastAPI tren cung EC2 (tat neu t3.micro thieu RAM)"
  type        = bool
  default     = true
}

variable "api_port" {
  description = "Port public cua FastAPI"
  type        = number
  default     = 8000
}

variable "allowed_cidr" {
  description = "Dai IP duoc phep truy cap app (vd: \"1.2.3.4/32\" de chi minh ban vao)"
  type        = string
  default     = "0.0.0.0/0"
}
