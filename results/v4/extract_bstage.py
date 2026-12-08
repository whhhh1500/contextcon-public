"""Write arm_bstage.jsonl = the B-stage (pre-fallback) answers inside each B' run."""
import json, sys
from pathlib import Path
for d in sys.argv[1:]:
    src = Path(d) / "arm_bprime.jsonl"; dst = Path(d) / "arm_bstage.jsonl"
    with dst.open("w") as f:
        for line in src.read_text().splitlines():
            if not line.strip(): continue
            r = json.loads(line)
            f.write(json.dumps({"id": r["id"], "pred": r.get("b_pred") or r.get("pred"),
                                "metrics": r.get("b_metrics") or r.get("metrics"),
                                "total_tokens": r.get("b_total_tokens", r.get("total_tokens", 0)),
                                "input_tokens": 0, "output_tokens": 0, "wall_s": 0,
                                "meko_errors": r.get("meko_errors")}) + "\n")
