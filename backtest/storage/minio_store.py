"""backtest/storage/minio_store.py — Optional MinIO storage for equity curves."""
from typing import Optional
import io

try:
    from minio import Minio
    from minio.error import S3Error
    _MINIO_AVAILABLE = True
except ImportError:
    _MINIO_AVAILABLE = False

from backtest.config import get_settings


def save_equity_curve(run_id: str, equity_curve: list[float]) -> str:
    """Save equity curve as Parquet to MinIO. Returns object path or '' if unavailable."""
    if not _MINIO_AVAILABLE:
        return ""
    settings = get_settings()
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        client = Minio(
            settings.minio_endpoint,
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key,
            secure=settings.minio_secure,
        )
        bucket = settings.minio_bucket
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)

        table = pa.table({"equity": equity_curve})
        buf = io.BytesIO()
        pq.write_table(table, buf)
        buf.seek(0)
        data = buf.getvalue()
        obj_path = f"equity_curves/{run_id}.parquet"
        client.put_object(bucket, obj_path, io.BytesIO(data), len(data))
        return f"s3://{bucket}/{obj_path}"
    except Exception:
        return ""
