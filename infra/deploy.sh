#!/usr/bin/env bash
# Run from AWS CloudShell inside the project folder (uses the CloudShell region).
# usage: bash infra/deploy.sh                      -> uploads this folder to S3 and deploys it (no GitHub needed)
#        bash infra/deploy.sh https://github.com/<user>/semantic-cache-cloud.git   -> instance clones the repo instead
set -euo pipefail
STACK=semcache
REGION="${SEMCACHE_REGION:-${AWS_REGION:-${AWS_DEFAULT_REGION:-us-east-1}}}"
cd "$(dirname "$0")/.."
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)

CODE_BUCKET="semcache-code-${ACCOUNT}-${REGION}"
aws s3api head-bucket --bucket "$CODE_BUCKET" 2>/dev/null || aws s3 mb "s3://$CODE_BUCKET" --region "$REGION"
aws s3api put-public-access-block --bucket "$CODE_BUCKET" \
  --public-access-block-configuration BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true

# 1. Gemini API key -> private, encrypted S3 object (typing is hidden; the key never enters the code)
KEY_OBJ="s3://$CODE_BUCKET/secrets/gemini_api_key"
if ! aws s3 ls "$KEY_OBJ" >/dev/null 2>&1; then
  read -rsp "Paste your Gemini API key (hidden, press Enter to skip and use the mock LLM): " KEY; echo
  if [ -n "${KEY:-}" ]; then
    printf '%s' "$KEY" | aws s3 cp - "$KEY_OBJ" --sse AES256 --region "$REGION" >/dev/null
    unset KEY
    echo "key stored (private, encrypted): $KEY_OBJ"
  fi
else
  echo "Gemini key already stored: $KEY_OBJ"
fi

# 2. where the instance gets the code from
if [ -n "${1:-}" ]; then
  CODE_URI="$1"
else
  tar --exclude='.git' --exclude='.venv' --exclude='evidence_*' --exclude='__pycache__' -czf /tmp/semcache-code.tar.gz .
  aws s3 cp /tmp/semcache-code.tar.gz "s3://$CODE_BUCKET/semcache-code.tar.gz" --region "$REGION"
  CODE_URI="s3://$CODE_BUCKET/semcache-code.tar.gz"
fi
echo "code source: $CODE_URI"

# 3. instance type and AMI available in this region (no SSM lookups: some sandbox accounts block SSM)
ITYPE=""
for T in m7i-flex.large c7i-flex.large t3.small; do
  if [ -n "$(aws ec2 describe-instance-type-offerings --location-type region --region "$REGION" \
        --filters Name=instance-type,Values=$T --query 'InstanceTypeOfferings[0].InstanceType' --output text 2>/dev/null | grep -v None)" ]; then
    ITYPE=$T; break
  fi
done
ITYPE=${ITYPE:-t3.small}
AMI=$(aws ec2 describe-images --owners amazon --region "$REGION" \
  --filters "Name=name,Values=al2023-ami-2023.*-kernel-*-x86_64" "Name=state,Values=available" \
  --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
echo "region: $REGION   instance type: $ITYPE   AMI: $AMI"

# 4. build everything
echo "creating stack '$STACK' (about 3-4 minutes)..."
aws cloudformation deploy \
  --template-file infra/stack.yaml \
  --stack-name "$STACK" \
  --region "$REGION" \
  --capabilities CAPABILITY_IAM \
  --parameter-overrides CodeUri="$CODE_URI" InstanceType="$ITYPE" LatestAmiId="$AMI"

aws cloudformation describe-stacks --stack-name "$STACK" --region "$REGION" \
  --query "Stacks[0].Outputs[].[OutputKey,OutputValue]" --output table
echo
echo "The instance now installs the project and runs the offline experiment (about 30-40 minutes)."
echo "Check progress with:  bash infra/status.sh"
