"""Print real saved progress and a rate-based ETA without touching GPU work."""
from datetime import datetime, timezone
from pathlib import Path
import json
import time

now = time.time()
for model in ("qwen", "llava"):
    root = Path("artifacts/issue23/dev") / model
    path = root / "results.jsonl"
    if not path.exists():
        print(model, "not yet measuring", flush=True)
        continue
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    expected = len(json.loads((root / "identity.json").read_text())["question_ids"]) * 11
    # Modification time of identity precedes loading/warmup. The estimate includes
    # that startup time, and becomes more useful as completed rows accumulate.
    elapsed = now - (root / "identity.json").stat().st_mtime
    remaining = max(0, expected - len(rows))
    eta_seconds = remaining * elapsed / len(rows) if rows else None
    eta = datetime.fromtimestamp(now + eta_seconds, timezone.utc).isoformat() if eta_seconds is not None else None
    print(json.dumps({"model":model, "rows":len(rows), "expected":expected,
                      "elapsed_seconds":elapsed, "eta_seconds":eta_seconds,"eta_utc":eta}), flush=True)
