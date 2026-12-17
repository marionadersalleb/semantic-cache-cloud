#!/usr/bin/env bash
# Run from AWS CloudShell BEFORE the session ends: copies results/logs from S3 and zips them
# so you can download the zip (CloudShell: Actions -> Download file) and keep it after the account is cleaned up.
set -euo pipefail
REGION="${SEMCACHE_REGION:-${AWS_REGION:-${AWS_DEFAULT_REGION:-us-east-1}}}"
BUCKET=$(aws cloudformation describe-stacks --stack-name semcache --region $REGION \
  --query "Stacks[0].Outputs[?OutputKey=='Bucket'].OutputValue" --output text)
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
DEST="evidence_$STAMP"
mkdir -p "$DEST"
aws s3 sync "s3://$BUCKET/results" "$DEST/results" --region $REGION
aws s3 sync "s3://$BUCKET/artifacts" "$DEST/artifacts" --region $REGION --exclude "model_*"
aws s3 sync "s3://$BUCKET/logs" "$DEST/logs" --region $REGION
aws s3 cp "s3://$BUCKET/data/processed/summary.json" "$DEST/data_summary.json" --region $REGION || true
aws s3 ls "s3://$BUCKET" --recursive --human-readable --summarize --region $REGION > "$DEST/s3_listing.txt"
aws cloudformation describe-stacks --stack-name semcache --region $REGION > "$DEST/stack.json"
aws ec2 describe-instances --filters Name=tag:Project,Values=CS489-semantic-cache --region $REGION \
  --query "Reservations[].Instances[].[InstanceId,InstanceType,Placement.AvailabilityZone,LaunchTime,State.Name]" \
  --output table > "$DEST/ec2_instances.txt"
zip -qr "$DEST.zip" "$DEST"
echo "saved $DEST.zip"
echo "download it: CloudShell -> Actions -> Download file -> semantic-cache-cloud/$DEST.zip"
