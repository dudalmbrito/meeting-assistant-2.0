"""Local failed-upload retention metadata. Expiry flags files for manual review."""

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from mover_audio_v2 import preserve_failed_upload as retain


def retention_days():
    try:
        days = int(os.environ.get("MOVER_RECOVERY_REVIEW_DAYS", "30"))
    except ValueError as exc:
        raise ValueError(
            "MOVER_RECOVERY_REVIEW_DAYS must be between 1 and 3650."
        ) from exc
    if not 1 <= days <= 3650:
        raise ValueError("MOVER_RECOVERY_REVIEW_DAYS must be between 1 and 3650.")
    return days


def preserve_failed_upload(path, output, outcome):
    # Validate configuration before moving the upload.
    days = retention_days()
    identifier = retain(path, output, outcome)
    if identifier is None:
        return None
    receipt = Path(output) / "_recovery" / f"{identifier}.json"
    metadata = json.loads(receipt.read_bytes())
    now = datetime.now(timezone.utc)
    metadata.update(
        retention_policy="manual-review-no-auto-delete-v1",
        retained_utc=now.isoformat(),
        review_after_utc=(now + timedelta(days=days)).isoformat(),
    )
    temporary = receipt.with_suffix(".partial")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream)
    temporary.replace(receipt)
    return identifier
