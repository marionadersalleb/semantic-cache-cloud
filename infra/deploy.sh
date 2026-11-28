#!/usr/bin/env bash
# Run from the Lab IDE terminal at the start of every sandbox session.
# usage: bash infra/deploy.sh https://github.com/<user>/semantic-cache-cloud.git
set -euo pipefail
REPO_URL="${1:?usage: bash infra/deploy.sh https://github.com/<user>/semantic-cache-cloud.git}"
STACK=semcache
REGION=us-east-1
PARAM=/semcache/gemini_api_key
cd "$(dirname "$0")/.."

# 1. Gemini API key -> SSM Parameter Store (asked once per session; typing is hidden; never committed)
if ! aws ssm get-parameter --name "$PARAM" --region "$REGION" >/dev/null 2>&1; then
  read -rsp "Paste your Gemini API key (hidden, press Enter to skip and use the mock LLM): " KEY; echo
  if [ -n "${KEY:-}" ]; then
    aws ssm put-parameter --name "$PARAM" --type SecureString --value "$KEY" --overwrite --region "$REGION" >/dev/null 2>&1 \
      || aws ssm put-parameter --name "$PARAM" --type String --value "$KEY" --overwrite --region "$REGION" >/dev/null
    echo "key stored in SSM Parameter Store: $PARAM"
  fi
fi

# 2. build everything
echo "creating stack '$STACK' (about 3-4 minutes)..."
aws cloudformation deploy \
  --template-file infra/stack.yaml \
  --stack-name "$STACK" \
  --region "$REGION" \
  --parameter-overrides RepoUrl="$REPO_URL"

aws cloudformation describe-stacks --stack-name "$STACK" --region "$REGION" \
  --query "Stacks[0].Outputs[].[OutputKey,OutputValue]" --output table
echo
echo "The instance now installs the project and runs the offline experiment (about 20-30 minutes)."
echo "Check progress with:  bash infra/status.sh"
