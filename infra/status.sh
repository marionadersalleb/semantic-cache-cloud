#!/usr/bin/env bash
# Shows where the bootstrap is and whether the API answers. Run from AWS CloudShell.
set -uo pipefail
REGION="${SEMCACHE_REGION:-${AWS_REGION:-${AWS_DEFAULT_REGION:-us-east-1}}}"
OUT=$(aws cloudformation describe-stacks --stack-name semcache --region $REGION --query "Stacks[0].Outputs" --output json)
IP=$(echo "$OUT" | python3 -c "import json,sys;print({o['OutputKey']:o['OutputValue'] for o in json.load(sys.stdin)}['PublicIp'])")
BUCKET=$(echo "$OUT" | python3 -c "import json,sys;print({o['OutputKey']:o['OutputValue'] for o in json.load(sys.stdin)}['Bucket'])")
echo "instance IP : $IP"
echo "bucket      : $BUCKET"
echo "--- S3 contents"
aws s3 ls "s3://$BUCKET/" --recursive --region $REGION | awk '{print $3, $4}' | head -40
echo "--- API health"
curl -s --max-time 5 "http://$IP:8000/health" || echo "API not up yet (bootstrap still running)"
echo
echo "Demo page: http://$IP:8000/"
