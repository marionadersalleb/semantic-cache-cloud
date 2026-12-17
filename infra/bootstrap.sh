#!/bin/bash
# Runs once on an EC2 instance (called from the CloudFormation UserData / launch template).
# usage: bootstrap.sh <bucket> <region> <run_offline:true|false> [s3 uri of the Gemini key] [mode]
#   mode = serve  : Auto Scaling web instance - downloads the tuned artifacts from S3 and starts the API
#          worker : experiment instance - runs the offline experiment, uploads results, then stops itself
set -euxo pipefail
BUCKET="$1"; REGION="$2"; RUN_OFFLINE="${3:-true}"; KEY_URI="${4:-}"; MODE="${5:-serve}"
APP=/opt/semcache
LOG=/var/log/semcache-bootstrap.log
upload_log() { aws s3 cp "$LOG" "s3://$BUCKET/logs/bootstrap.log" --region "$REGION" || true; }
trap upload_log EXIT

# 1. swap (safety margin: installing torch and loading QQP can spike memory)
if [ ! -f /swapfile ]; then
  fallocate -l 4G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
fi

# 2. python environment
dnf install -y python3.11 python3.11-pip
python3.11 -m venv $APP/.venv
$APP/.venv/bin/pip install --upgrade pip
$APP/.venv/bin/pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
$APP/.venv/bin/pip install -r $APP/requirements.txt
$APP/.venv/bin/pip install -e $APP

# 3. environment for every process (no secrets here: the Gemini key is read from SSM at runtime)
TOKEN=$(curl -s -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 300")
IID=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/instance-id)
ITYPE=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/instance-type)
cat > /etc/semcache.env <<EOF
SEMCACHE_BUCKET=$BUCKET
SEMCACHE_REGION=$REGION
AWS_DEFAULT_REGION=$REGION
INSTANCE_ID=$IID
INSTANCE_TYPE=$ITYPE
HF_HOME=$APP/.hf
TOKENIZERS_PARALLELISM=false
SEMCACHE_KEY_S3_URI=$KEY_URI
EOF
chown -R ec2-user:ec2-user $APP
echo 'set -a; source /etc/semcache.env; set +a; cd /opt/semcache; source .venv/bin/activate' >> /home/ec2-user/.bashrc

# 4. offline experiment (data -> S3, thresholds, results -> S3)
if [ "$RUN_OFFLINE" = "true" ]; then
  sudo -u ec2-user bash -c "set -a; source /etc/semcache.env; set +a; cd $APP && .venv/bin/python experiments/run_offline.py" \
    2>&1 | tee -a /var/log/semcache-offline.log
  aws s3 cp /var/log/semcache-offline.log "s3://$BUCKET/logs/offline.log" --region "$REGION" || true
fi

# worker: the job is done -> upload logs and stop the instance (no idle compute)
if [ "$MODE" = "worker" ]; then
  touch $APP/BOOTSTRAP_DONE
  echo "worker finished at $(date -u); stopping the instance"
  upload_log
  shutdown -h +1
  exit 0
fi

# 5. API as a systemd service
cat > /etc/systemd/system/semcache-api.service <<EOF
[Unit]
Description=Semantic cache API
After=network-online.target
[Service]
User=ec2-user
WorkingDirectory=$APP
EnvironmentFile=/etc/semcache.env
ExecStart=$APP/.venv/bin/uvicorn semcache.api:app --host 0.0.0.0 --port 8000
Restart=on-failure
[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now semcache-api
touch $APP/BOOTSTRAP_DONE
echo "bootstrap finished at $(date -u)"
