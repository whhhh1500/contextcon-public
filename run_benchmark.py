#!/usr/bin/env python3
"""Run the ContextCon HotpotQA A/B benchmark on a local CPU model + Meko.

No paid LLM API is called. Does not submit or publish anything.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arm_a import run_arm_a
from arm_b import run_arm_b
from arm_bprime import run_arm_bprime
from hotpot_eval import evaluate, exact_match_score, f1_score, supporting_metrics
from hotpot_loader import context_markdown, load_hotpot, sample_examples
from llm_client import DEFAULT_MODEL_NAME, LocalLlama
from meko_client import MekoClient

RESULTS = ROOT / "results"
DATAPACK_NAME = "ctxcon-hotpot-b50"


def _load_jsonl(path: Path) -> dict[str, dict]:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[row["id"]] = row
    return out


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _row_metrics(ex: dict, pred: dict) -> dict:
    em = exact_match_score(str(pred.get("answer") or ""), str(ex.get("answer") or ""))
    f1 = f1_score(str(pred.get("answer") or ""), str(ex.get("answer") or ""))
    sp_em, sp_f1 = supporting_metrics(pred.get("sp") or [], ex.get("supporting_facts") or [])
    return {"em": em, "f1": f1, "sp_em": sp_em, "sp_f1": sp_f1}


def upload_kb(meko: MekoClient, datapack_id: str, batch: list[dict], manifest_path: Path) -> dict:
    if manifest_path.exists():
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        if man.get("datapack_id") == datapack_id and man.get("n") == len(batch) and man.get("state") == "completed":
            return man
    # one combined markdown file is simpler and stays under the 5 MB Free cap
    parts = ["# HotpotQA distractor contexts for ContextCon Theme 08\n"]
    for ex in batch:
        parts.append(context_markdown(ex))
        parts.append("\n")
    content = "\n".join(parts).encode("utf-8")
    print(f"Uploading KB file ({len(content)} bytes, {len(batch)} questions) ...", flush=True)
    status = meko.upload_knowledge_file(datapack_id, "hotpot_sample50.md", content, timeout_s=180)
    man = {
        "datapack_id": datapack_id,
        "n": len(batch),
        "filename": "hotpot_sample50.md",
        "bytes": len(content),
        "status": status,
        "state": (status or {}).get("state") if isinstance(status, dict) else status,
    }
    manifest_path.write_text(json.dumps(man, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("KB status:", man["state"], flush=True)
    return man


def summarize(batch: list[dict], rows: dict[str, dict], arm: str) -> dict:
    golds = batch
    preds = {qid: (row.get("pred") or {"answer": "", "sp": []}) for qid, row in rows.items()}
    metrics = evaluate(golds, preds)
    toks_in = toks_out = wall = 0.0
    n = 0
    for ex in batch:
        row = rows.get(ex["_id"])
        if not row:
            continue
        n += 1
        toks_in += row.get("input_tokens") or 0
        toks_out += row.get("output_tokens") or 0
        wall += row.get("wall_s") or 0
    metrics.update(
        {
            "arm": arm,
            "n_ran": n,
            "input_tokens_sum": int(toks_in),
            "output_tokens_sum": int(toks_out),
            "total_tokens_sum": int(toks_in + toks_out),
            "input_tokens_mean": (toks_in / n) if n else 0.0,
            "output_tokens_mean": (toks_out / n) if n else 0.0,
            "total_tokens_mean": ((toks_in + toks_out) / n) if n else 0.0,
            "wall_s_sum": wall,
            "wall_s_mean": (wall / n) if n else 0.0,
        }
    )
    return metrics


def write_table(batch: list[dict], a_rows: dict, b_rows: dict, a_sum: dict, b_sum: dict, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "id", "type", "gold",
        "a_answer", "a_em", "a_f1", "a_sp_f1", "a_tokens", "a_wall_s",
        "b_answer", "b_em", "b_f1", "b_sp_f1", "b_tokens", "b_wall_s",
    ]
    with dest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for ex in batch:
            qid = ex["_id"]
            a = a_rows.get(qid) or {}
            b = b_rows.get(qid) or {}
            am = _row_metrics(ex, a.get("pred") or {}) if a else {}
            bm = _row_metrics(ex, b.get("pred") or {}) if b else {}
            w.writerow(
                {
                    "id": qid,
                    "type": ex.get("type"),
                    "gold": ex.get("answer"),
                    "a_answer": (a.get("pred") or {}).get("answer", ""),
                    "a_em": am.get("em", ""),
                    "a_f1": am.get("f1", ""),
                    "a_sp_f1": am.get("sp_f1", ""),
                    "a_tokens": a.get("total_tokens", ""),
                    "a_wall_s": round(a.get("wall_s") or 0, 3) if a else "",
                    "b_answer": (b.get("pred") or {}).get("answer", ""),
                    "b_em": bm.get("em", ""),
                    "b_f1": bm.get("f1", ""),
                    "b_sp_f1": bm.get("sp_f1", ""),
                    "b_tokens": b.get("total_tokens", ""),
                    "b_wall_s": round(b.get("wall_s") or 0, 3) if b else "",
                }
            )

    def pct(x):
        return f"{100 * x:.1f}%" if isinstance(x, float) else str(x)

    def tok(m, key):
        return f"{m.get(key, 0):.0f}"

    md = []
    md.append("# ContextCon HotpotQA A/B 小规模基准结果")
    md.append("")
    md.append(f"- 数据集：HotpotQA distractor dev，固定 seed=0 抽 {a_sum.get('n_ran', 0)} 题（HF `hotpotqa/hotpot_qa` validation parquet）。")
    md.append(f"- 模型：本地 CPU `{DEFAULT_MODEL_NAME}`，temperature=0。未调用任何付费 LLM API。")
    md.append("- Arm A：planner / researcher / answerer 每步都能看到全部 10 段 context 和上游全文。")
    md.append("- Arm B：同一批段落上传到 Meko KB；智能体只看到 knowledgebase_search / memory_search 的 top-k。")
    md.append("")
    md.append("| 指标 | Arm A（无 Meko） | Arm B（有 Meko） | 相对变化 |")
    md.append("|---|---:|---:|---:|")

    def row(label, ka, kb, fmt="pct"):
        va, vb = a_sum.get(ka, 0), b_sum.get(kb or ka, 0)
        if fmt == "pct":
            sa, sb = pct(va), pct(vb)
            delta = f"{100 * (vb - va):+.1f} pp" if isinstance(va, float) else ""
        else:
            sa, sb = f"{va:.1f}", f"{vb:.1f}"
            if va:
                delta = f"{(vb - va) / va * 100:+.1f}%"
            else:
                delta = ""
        md.append(f"| {label} | {sa} | {sb} | {delta} |")

    row("EM", "em", "em")
    row("F1", "f1", "f1")
    row("Supporting-fact EM", "sp_em", "sp_em")
    row("Supporting-fact F1", "sp_f1", "sp_f1")
    row("题均 input tokens", "input_tokens_mean", "input_tokens_mean", "num")
    row("题均 output tokens", "output_tokens_mean", "output_tokens_mean", "num")
    row("题均 total tokens", "total_tokens_mean", "total_tokens_mean", "num")
    row("题均墙钟（秒）", "wall_s_mean", "wall_s_mean", "num")
    md.append("")
    md.append(f"A 合计 tokens {a_sum.get('total_tokens_sum', 0)}，B 合计 {b_sum.get('total_tokens_sum', 0)}。")
    md.append("B 的检索返回未计入 LLM tokens（按 BUILD_BRIEF，检索字符应另行报告）。")
    md.append("")
    (dest.with_suffix(".md")).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--llm-seed", type=int, default=None, help="llama.cpp sampling seed (temperature still 0)")
    ap.add_argument("--data", type=str, default=str(ROOT / "data" / "hotpot_sample50.json"))
    ap.add_argument("--arm", choices=["a", "b", "both", "bp"], default="both")
    ap.add_argument("--skip-upload", action="store_true")
    ap.add_argument("--outdir", type=str, default="", help="directory for jsonl/summary; default results/")
    args = ap.parse_args()

    outdir = Path(args.outdir) if args.outdir else RESULTS
    outdir.mkdir(parents=True, exist_ok=True)
    data = load_hotpot(args.data)
    batch = sample_examples(data, n=args.n, seed=args.seed)
    print(f"Loaded {len(data)} examples, running n={len(batch)} sample_seed={args.seed} llm_seed={args.llm_seed} out={outdir}", flush=True)

    print("Loading local GGUF ...", flush=True)
    t_load = time.time()
    llm = LocalLlama()
    llm.default_seed = args.llm_seed
    print(f"Model ready in {time.time() - t_load:.1f}s", flush=True)

    a_path = outdir / "arm_a.jsonl"
    b_path = outdir / "arm_b.jsonl"
    a_rows = _load_jsonl(a_path)
    b_rows = _load_jsonl(b_path)

    if args.arm in {"a", "both"}:
        todo = [ex for ex in batch if ex["_id"] not in a_rows]
        print(f"Arm A: {len(a_rows)} done, {len(todo)} to run", flush=True)
        for i, ex in enumerate(todo, 1):
            try:
                row = run_arm_a(ex, llm)
                row["metrics"] = _row_metrics(ex, row["pred"])
            except Exception as e:
                row = {
                    "id": ex["_id"],
                    "arm": "A",
                    "error": f"{type(e).__name__}: {e}",
                    "pred": {"answer": "", "sp": []},
                    "traceback": traceback.format_exc()[-1500:],
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "wall_s": 0,
                }
            _append_jsonl(a_path, row)
            a_rows[ex["_id"]] = row
            m = row.get("metrics") or {}
            print(
                f"A {len(a_rows)}/{len(batch)} {ex['_id']} em={m.get('em')} f1={m.get('f1', 0):.2f} "
                f"tok={row.get('total_tokens')} {row.get('wall_s', 0):.1f}s",
                flush=True,
            )

    if args.arm in {"b", "both"}:
        print("Connecting Meko ...", flush=True)
        meko = MekoClient()
        init = meko.initialize()
        proto = init.get("protocolVersion") if isinstance(init, dict) else None
        print("MCP initialized, protocol=", proto, flush=True)
        datapack_id = meko.ensure_datapack(
            DATAPACK_NAME,
            description="ContextCon theme 08 HotpotQA A/B benchmark (local, not a submission)",
        )
        print("datapack_id", datapack_id, flush=True)
        (RESULTS / "datapack.json").write_text(
            json.dumps({"datapack_id": datapack_id, "name": DATAPACK_NAME}, indent=2) + "\n",
            encoding="utf-8",
        )
        if not args.skip_upload:
            upload_kb(meko, datapack_id, batch, RESULTS / "kb_manifest.json")
        todo = [ex for ex in batch if ex["_id"] not in b_rows]
        print(f"Arm B: {len(b_rows)} done, {len(todo)} to run", flush=True)
        for i, ex in enumerate(todo, 1):
            try:
                row = run_arm_b(ex, llm, meko, datapack_id)
                row["metrics"] = _row_metrics(ex, row["pred"])
            except Exception as e:
                row = {
                    "id": ex["_id"],
                    "arm": "B",
                    "error": f"{type(e).__name__}: {e}",
                    "pred": {"answer": "", "sp": []},
                    "traceback": traceback.format_exc()[-2000:],
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "wall_s": 0,
                }
            _append_jsonl(b_path, row)
            b_rows[ex["_id"]] = row
            m = row.get("metrics") or {}
            errn = len(row.get("meko_errors") or [])
            print(
                f"B {len(b_rows)}/{len(batch)} {ex['_id']} em={m.get('em')} f1={m.get('f1', 0):.2f} "
                f"tok={row.get('total_tokens')} {row.get('wall_s', 0):.1f}s meko_err={errn}",
                flush=True,
            )

    if args.arm == "bp":
        bp_path = outdir / "arm_bprime.jsonl"
        bp_rows = _load_jsonl(bp_path)
        print("Connecting Meko ...", flush=True)
        meko = MekoClient()
        meko.initialize()
        datapack_id = meko.ensure_datapack(
            DATAPACK_NAME,
            description="ContextCon theme 08 HotpotQA A/B benchmark (local, not a submission)",
        )
        todo = [ex for ex in batch if ex["_id"] not in bp_rows]
        print(f"Arm B': {len(bp_rows)} done, {len(todo)} to run", flush=True)
        for ex in todo:
            try:
                row = run_arm_bprime(ex, llm, meko, datapack_id)
                row["metrics"] = _row_metrics(ex, row["pred"])
                row["b_metrics"] = _row_metrics(ex, row.get("b_pred") or {})
            except Exception as e:
                row = {
                    "id": ex["_id"], "arm": "Bprime", "error": f"{type(e).__name__}: {e}",
                    "pred": {"answer": "", "sp": []}, "traceback": traceback.format_exc()[-2000:],
                    "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "wall_s": 0,
                    "metrics": _row_metrics(ex, {}), "fallback": False,
                }
            _append_jsonl(bp_path, row)
            bp_rows[ex["_id"]] = row
            m = row.get("metrics") or {}
            print(
                f"BP {len(bp_rows)}/{len(batch)} {ex['_id']} em={m.get('em')} f1={m.get('f1', 0):.2f} "
                f"fb={row.get('fallback')} {row.get('signals_fired')} tok={row.get('total_tokens')} "
                f"(B {row.get('b_total_tokens')}) {row.get('wall_s', 0):.1f}s",
                flush=True,
            )
        bp_sum = summarize(batch, bp_rows, "Bprime")
        bp_sum["fallback_rate"] = sum(1 for r in bp_rows.values() if r.get("fallback")) / max(1, len(bp_rows))
        (outdir / "summary_bprime.json").write_text(json.dumps(bp_sum, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("Wrote", outdir / "summary_bprime.json", flush=True)
        return

    a_sum = summarize(batch, a_rows, "A")
    b_sum = summarize(batch, b_rows, "B")
    summary = {
        "n": len(batch),
        "seed": args.seed,
        "model": DEFAULT_MODEL_NAME,
        "cost_usd": 0,
        "arm_a": a_sum,
        "arm_b": b_sum,
        "note": "local CPU model; not a contest submission; LLM usage from llama.cpp token counts",
        "llm_seed": args.llm_seed,
        "outdir": str(outdir),
    }
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_table(batch, a_rows, b_rows, a_sum, b_sum, outdir / "comparison.csv")
    print("Wrote", outdir / "summary.json", outdir / "comparison.csv", outdir / "comparison.md", flush=True)


if __name__ == "__main__":
    main()
