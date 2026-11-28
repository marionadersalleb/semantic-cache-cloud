"""Thin AWS helpers: S3 sync, CloudWatch metrics and CloudWatch Logs. All are no-ops without a bucket / credentials."""
from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)


def _client(service: str, cfg: dict):
    import boto3

    return boto3.client(service, region_name=cfg["aws"]["region"])


def s3_upload_dir(cfg: dict, local_dir: Path, prefix: str) -> int:
    bucket = cfg["aws"]["bucket"]
    if not bucket:
        log.info("no bucket configured; skipping upload of %s", local_dir)
        return 0
    s3, n = _client("s3", cfg), 0
    for f in Path(local_dir).rglob("*"):
        if f.is_file():
            key = f"{prefix.rstrip('/')}/{f.relative_to(local_dir).as_posix()}"
            s3.upload_file(str(f), bucket, key)
            n += 1
    log.info("uploaded %d files to s3://%s/%s", n, bucket, prefix)
    return n


def s3_download_dir(cfg: dict, prefix: str, local_dir: Path) -> int:
    bucket = cfg["aws"]["bucket"]
    if not bucket:
        return 0
    s3, n = _client("s3", cfg), 0
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix.rstrip("/") + "/"):
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(prefix.rstrip("/")) + 1 :]
            dest = Path(local_dir) / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, obj["Key"], str(dest))
            n += 1
    return n


class Metrics:
    """Buffered CloudWatch custom metrics (namespace SemanticCache)."""

    def __init__(self, cfg: dict, enabled: bool = True):
        self.ns = cfg["aws"]["metrics_namespace"]
        self.buf: list[dict] = []
        self.cw = None
        if enabled and cfg["aws"]["bucket"]:
            try:
                self.cw = _client("cloudwatch", cfg)
            except Exception as exc:  # noqa: BLE001
                log.warning("CloudWatch disabled: %s", exc)

    def put(self, name: str, value: float, unit: str = "None", **dims) -> None:
        if not self.cw:
            return
        self.buf.append(
            {
                "MetricName": name,
                "Value": float(value),
                "Unit": unit,
                "Dimensions": [{"Name": k, "Value": str(v)} for k, v in dims.items()],
            }
        )
        if len(self.buf) >= 20:
            self.flush()

    def flush(self) -> None:
        if self.cw and self.buf:
            try:
                self.cw.put_metric_data(Namespace=self.ns, MetricData=self.buf)
            except Exception as exc:  # noqa: BLE001
                log.warning("put_metric_data failed: %s", exc)
            self.buf = []


def setup_logging(cfg: dict, stream: str) -> None:
    """Log to stdout and, when running on AWS, to CloudWatch Logs group /semcache."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not cfg["aws"]["bucket"]:
        return
    try:
        import watchtower

        handler = watchtower.CloudWatchLogHandler(
            log_group_name=cfg["aws"]["log_group"],
            log_stream_name=stream,
            boto3_client=_client("logs", cfg),
            create_log_group=False,
        )
        logging.getLogger().addHandler(handler)
    except Exception as exc:  # noqa: BLE001
        logging.getLogger(__name__).warning("CloudWatch Logs disabled: %s", exc)
