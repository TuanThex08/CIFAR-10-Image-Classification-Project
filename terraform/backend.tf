# State luu tren S3 de ca may local va GitHub Actions dung chung 1 state.
# Bucket nay tao TAY 1 lan bang AWS CLI (khong de Terraform quan ly chinh no).
# use_lockfile: khoa state bang file .tflock tren S3 (Terraform >= 1.10), khong can DynamoDB.
terraform {
  backend "s3" {
    bucket       = "cifar10-app-tfstate-697961193378"
    key          = "cifar10-app/terraform.tfstate"
    region       = "ap-southeast-2"
    encrypt      = true
    use_lockfile = true
  }
}
