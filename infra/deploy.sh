#!/usr/bin/env bash
# Run from AWS CloudShell inside the project folder (uses the CloudShell region).
# usage: bash infra/deploy.sh                      -> uploads this folder to S3 and deploys it (no GitHub needed)
#        RUN_WORKER=true bash infra/deploy.sh      -> also starts the experiment instance (reruns the offline experiment)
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

# 3. instance types and AMI available in this region (no SSM lookups: some sandbox accounts block SSM)
offered() {
  [ -n "$(aws ec2 describe-instance-type-offerings --location-type region --region "$REGION" \
      --filters Name=instance-type,Values=$1 --query 'InstanceTypeOfferings[0].InstanceType' --output text 2>/dev/null | grep -v None)" ]
}
SERVE_TYPE=""; for T in c7i-flex.large m7i-flex.large t3.small; do offered $T && { SERVE_TYPE=$T; break; }; done
WORKER_TYPE=""; for T in m7i-flex.large c7i-flex.large; do offered $T && { WORKER_TYPE=$T; break; }; done
AMI=$(aws ec2 describe-images --owners amazon --region "$REGION" \
  --filters "Name=name,Values=al2023-ami-2023.*-kernel-*-x86_64" "Name=state,Values=available" \
  --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
RUN_WORKER="${RUN_WORKER:-false}"
echo "region: $REGION   web: ${SERVE_TYPE:-c7i-flex.large}   worker: ${WORKER_TYPE:-m7i-flex.large} (run: $RUN_WORKER)   AMI: $AMI"

# 4. build or update everything
echo "creating/updating stack '$STACK' (about 5-8 minutes: NAT gateway and load balancer take a while)..."
aws cloudformation deploy \
  --template-file infra/stack.yaml \
  --stack-name "$STACK" \
  --region "$REGION" \
  --capabilities CAPABILITY_IAM \
  --parameter-overrides CodeUri="$CODE_URI" ServeInstanceType="${SERVE_TYPE:-c7i-flex.large}" \
      WorkerInstanceType="${WORKER_TYPE:-m7i-flex.large}" LatestAmiId="$AMI" RunWorker="$RUN_WORKER"

# 5. let the Lambda summarise results that already exist (re-writing results.json fires the S3 event)
BUCKET=$(aws cloudformation describe-stacks --stack-name "$STACK" --region "$REGION" \
  --query "Stacks[0].Outputs[?OutputKey=='Bucket'].OutputValue" --output text)
for K in $(aws s3api list-objects-v2 --bucket "$BUCKET" --prefix results/offline_ --region "$REGION" \
            --query "Contents[?ends_with(Key,'results.json')].Key" --output text 2>/dev/null); do
  [ "$K" = "None" ] && continue
  aws s3 cp "s3://$BUCKET/$K" "s3://$BUCKET/$K" --metadata-directive REPLACE --region "$REGION" >/dev/null && echo "summarising $K"
done

aws cloudformation describe-stacks --stack-name "$STACK" --region "$REGION" \
  --query "Stacks[0].Outputs[].[OutputKey,OutputValue]" --output table
echo
echo "The web instances now install the project and load the tuned models from S3 (about 10-12 minutes)."
echo "Check progress with:  bash infra/status.sh"
