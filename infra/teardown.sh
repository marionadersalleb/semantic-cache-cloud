#!/usr/bin/env bash
# Deletes everything the project created, so the account stops spending credits.
# Run collect_results.sh FIRST. usage: bash infra/teardown.sh
set -uo pipefail
REGION="${SEMCACHE_REGION:-${AWS_REGION:-${AWS_DEFAULT_REGION:-us-east-1}}}"
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
echo "deleting stack semcache (load balancer, NAT gateway, Auto Scaling group, Lambda... about 5 minutes)"
aws cloudformation delete-stack --stack-name semcache --region $REGION
aws cloudformation wait stack-delete-complete --stack-name semcache --region $REGION && echo "stack deleted"
# the data bucket is versioned and kept by the stack (DeletionPolicy Retain): remove every version, then the bucket
for B in "semcache-${ACCOUNT}-${REGION}" "semcache-code-${ACCOUNT}-${REGION}"; do
  python3 - "$B" "$REGION" <<'PY'
import sys, boto3
name, region = sys.argv[1], sys.argv[2]
b = boto3.resource("s3", region_name=region).Bucket(name)
try:
    b.object_versions.delete(); b.delete(); print("removed bucket", name)
except Exception as exc:
    print("bucket", name, "-", str(exc)[:120])
PY
done
aws cloudformation delete-stack --stack-name semcache-team --region $REGION 2>/dev/null && echo "team users stack deleted"
echo "done - check Billing > Credits to confirm nothing keeps running"
