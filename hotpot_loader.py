"""Load HotpotQA-shaped JSON (official distractor format or a local fixture).

Also accepts the HuggingFace hotpotqa/hotpot_qa distractor parquet (validation).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_FIXTURE = ROOT / "fixtures" / "sample_hotpot.json"
DEFAULT_PARQUET = ROOT / "data" / "hotpot_dev_distractor.parquet"
DEFAULT_SAMPLE = ROOT / "data" / "hotpot_sample50.json"


def _from_hf_row(row: dict) -> dict:
    ctx = row.get("context") or {}
    titles = ctx.get("title") or []
    sents_list = ctx.get("sentences") or []
    context = []
    for title, sents in zip(titles, sents_list):
        context.append([title, list(sents)])
    sf = row.get("supporting_facts") or {}
    facts = []
    for title, sid in zip(sf.get("title") or [], sf.get("sent_id") or []):
        facts.append([title, int(sid)])
    return {
        "_id": row.get("_id") or row.get("id"),
        "question": row["question"],
        "answer": row["answer"],
        "context": context,
        "supporting_facts": facts,
        "type": row.get("type"),
        "level": row.get("level"),
    }


def load_parquet(path: str | Path) -> list[dict]:
    import pyarrow.parquet as pq

    table = pq.read_table(Path(path))
    cols = table.to_pydict()
    n = len(next(iter(cols.values())))
    out = []
    for i in range(n):
        row = {k: v[i] for k, v in cols.items()}
        out.append(_from_hf_row(row))
    return out


def load_hotpot(path: str | Path | None = None) -> list[dict]:
    if path is None:
        if DEFAULT_SAMPLE.exists():
            src = DEFAULT_SAMPLE
        elif DEFAULT_PARQUET.exists():
            return load_parquet(DEFAULT_PARQUET)
        else:
            src = DEFAULT_FIXTURE
    else:
        src = Path(path)
    if src.suffix.lower() in {".parquet", ".pq"}:
        return load_parquet(src)
    data = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{src} is not a list of HotpotQA examples")
    required = ("_id", "question", "answer", "context")
    for i, ex in enumerate(data):
        missing = [k for k in required if k not in ex]
        if missing:
            raise ValueError(f"example {i} missing {missing}")
    return data


def sample_examples(data: list[dict], n: int = 50, seed: int = 0) -> list[dict]:
    if n >= len(data):
        rng = random.Random(seed)
        out = list(data)
        rng.shuffle(out)
        return out
    rng = random.Random(seed)
    return rng.sample(data, n)


def paragraphs_text(example: dict) -> str:
    blocks = []
    for title, sents in example.get("context") or []:
        numbered = " ".join(f"({i}) {s}" for i, s in enumerate(sents))
        blocks.append(f"[{title}] {numbered}")
    return "\n".join(blocks)


def context_markdown(example: dict) -> str:
    """Markdown used for the Meko knowledge-base document.

    Do not include the question text: that would make retrieval just echo the query.
    """
    lines = [f"# QID {example['_id']}", ""]
    for title, sents in example.get("context") or []:
        lines.append(f"## {title}")
        for i, s in enumerate(sents):
            lines.append(f"{i}. {s}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
