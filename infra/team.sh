#!/usr/bin/env bash
# Creates one IAM user per team member (group semcache-team). Run once from CloudShell.
# Each password is typed hidden and must be changed at first sign-in.
set -euo pipefail
REGION="${SEMCACHE_REGION:-${AWS_REGION:-${AWS_DEFAULT_REGION:-us-east-1}}}"
cd "$(dirname "$0")/.."
read -rsp "Temporary password for mario.nader (12+ chars, upper, lower, digit, symbol): " P1; echo
read -rsp "Temporary password for abanoub.elwy (12+ chars, upper, lower, digit, symbol): " P2; echo
aws cloudformation deploy --template-file infra/team.yaml --stack-name semcache-team --region "$REGION" \
  --capabilities CAPABILITY_NAMED_IAM --parameter-overrides MarioPassword="$P1" AbanoubPassword="$P2"
unset P1 P2
aws cloudformation describe-stacks --stack-name semcache-team --region "$REGION" \
  --query "Stacks[0].Outputs[].[OutputKey,OutputValue]" --output table
