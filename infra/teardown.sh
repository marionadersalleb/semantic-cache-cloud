#!/usr/bin/env bash
# Deletes everything the project created, so the account stops spending credits.
# Run collect_results.sh FIRST. usage: bash infra/teardown.sh
set -uo pipefail
REGION="${SEMCACHE_REGION:-${AWS_REGION:-${AWS_DEFAULT_REGION:-us-east-1}}}"
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
for B in "semcache-${ACCOUNT}-${REGION}" "semcache-code-${ACCOUNT}-${REGION}"; do
  aws s3 rm "s3://$B" --recursive --region $REGION >/dev/null 2>&1 && echo "emptied $B"
done
aws cloudformation delete-stack --stack-name semcache --region $REGION
echo "deleting stack (about 3 minutes)..."
aws cloudformation wait stack-delete-complete --stack-name semcache --region $REGION && echo "stack deleted"
aws s3 rb "s3://semcache-code-${ACCOUNT}-${REGION}" --region $REGION >/dev/null 2>&1 && echo "removed code bucket"
aws ssm delete-parameter --name /semcache/gemini_api_key --region $REGION >/dev/null 2>&1 && echo "removed Gemini key from SSM"
echo "done - check Billing > Credits to confirm nothing keeps running"
