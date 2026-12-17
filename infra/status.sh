#!/usr/bin/env bash
# Shows the load balancer, the Auto Scaling instances and whether the API answers. Run from AWS CloudShell.
set -uo pipefail
REGION="${SEMCACHE_REGION:-${AWS_REGION:-${AWS_DEFAULT_REGION:-us-east-1}}}"
out() { aws cloudformation describe-stacks --stack-name semcache --region $REGION \
          --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text; }
URL=$(out DemoUrl); BUCKET=$(out Bucket); ASG=$(out AutoScalingGroup)
echo "demo URL    : $URL"
echo "bucket      : $BUCKET"
echo "--- Auto Scaling group $ASG"
aws autoscaling describe-auto-scaling-groups --auto-scaling-group-names "$ASG" --region $REGION \
  --query "AutoScalingGroups[0].{min:MinSize,desired:DesiredCapacity,max:MaxSize,instances:Instances[].[InstanceId,AvailabilityZone,LifecycleState,HealthStatus]}" --output yaml
echo "--- load balancer targets"
TG=$(aws elbv2 describe-target-groups --names semcache-tg --region $REGION --query "TargetGroups[0].TargetGroupArn" --output text)
aws elbv2 describe-target-health --target-group-arn "$TG" --region $REGION \
  --query "TargetHealthDescriptions[].[Target.Id,TargetHealth.State,TargetHealth.Reason]" --output table
echo "--- API health through the load balancer"
curl -s --max-time 5 "${URL}health" || echo "API not up yet (instances still installing; about 10 minutes after launch)"
echo
echo "--- latest experiment results in S3"
aws s3 ls "s3://$BUCKET/results/" --region $REGION | tail -5
