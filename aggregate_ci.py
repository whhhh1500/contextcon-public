#!/usr/bin/env python3
"""Aggregate 3-repeat Arm B runs vs a fixed Arm A; write mean and 95% t-interval."""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Student's t 0.975 quantile, df=2 (n=3)
T_CRIT = 4.302652729911275


def mean_ci(xs: list[float]) -> dict:
    n = len(xs)
    m = statistics.mean(xs)
    if n < 2:
        return {"n": n, "mean": m, "sd": 0.0, "low": m, "high": m}
    sd = statistics.stdev(xs)
    h = T_CRIT * sd / math.sqrt(n)
    return {"n": n, "mean": m, "sd": sd, "low": m - h, "high": m + h, "t_crit": T_CRIT, "method": "Student-t 95% df=n-1"}


def load_jsonl(path: Path) -> dict:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows[row["id"]] = row
    return rows


def summarize_rows(rows: dict) -> dict:
    n = len(rows)
    def avg(key, default=0.0):
        return sum(((r.get("metrics") or {}).get(key) if key in ("em", "f1", "sp_em", "sp_f1") else r.get(key)) or default for r in rows.values()) / n
    return {
        "n": n,
        "em": avg("em"),
        "f1": avg("f1"),
        "sp_em": avg("sp_em"),
        "sp_f1": avg("sp_f1"),
        "total_tokens_mean": avg("total_tokens"),
        "input_tokens_mean": avg("input_tokens"),
        "output_tokens_mean": avg("output_tokens"),
        "wall_s_mean": avg("wall_s"),
        "meko_error_rows": sum(1 for r in rows.values() if r.get("meko_errors")),
        "fallback_rate": sum(1 for r in rows.values() if r.get("fallback")) / n,
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default=str(ROOT / "results" / "v1" / "arm_a.jsonl"))
    ap.add_argument("--b-dirs", nargs="+", default=[
        str(ROOT / "results" / "v2" / "seed0"),
        str(ROOT / "results" / "v2" / "seed1"),
        str(ROOT / "results" / "v2" / "seed2"),
    ])
    ap.add_argument("--out", default=str(ROOT / "results" / "v2" / "repeats_ci.json"))
    ap.add_argument("--a-dirs", nargs="*", default=None, help="per-seed Arm A dirs (paired with --b-dirs)")
    ap.add_argument("--title", default="v2")
    ap.add_argument("--b-file", default="arm_b.jsonl", help="jsonl name inside each --b-dirs dir")
    ap.add_argument("--b-label", default="B")
    args = ap.parse_args()

    a = load_jsonl(Path(args.a))
    a_sum = summarize_rows(a)
    a_runs = []
    if args.a_dirs:
        if len(args.a_dirs) != len(args.b_dirs):
            raise SystemExit("--a-dirs and --b-dirs must pair up")
        for d in args.a_dirs:
            ar = load_jsonl(Path(d) / "arm_a.jsonl")
            if not ar:
                raise SystemExit(f"missing {d}/arm_a.jsonl")
            a_runs.append(summarize_rows(ar))
    runs = []
    for i, d in enumerate(args.b_dirs):
        if a_runs:
            a_sum = a_runs[i]
        path = Path(d) / args.b_file
        b = load_jsonl(path)
        if not b:
            raise SystemExit(f"missing {path}")
        s = summarize_rows(b)
        s["dir"] = d
        s["token_reduction"] = 1.0 - (s["total_tokens_mean"] / a_sum["total_tokens_mean"]) if a_sum["total_tokens_mean"] else 0.0
        s["f1_delta"] = s["f1"] - a_sum["f1"]
        s["em_delta"] = s["em"] - a_sum["em"]
        s["sp_f1_delta"] = s["sp_f1"] - a_sum["sp_f1"]
        runs.append(s)

    keys = ["em", "f1", "sp_em", "sp_f1", "total_tokens_mean", "input_tokens_mean", "output_tokens_mean", "wall_s_mean", "token_reduction", "f1_delta", "em_delta", "sp_f1_delta", "fallback_rate"]
    ci = {k: mean_ci([r[k] for r in runs]) for k in keys}
    a_ci = {k: mean_ci([r[k] for r in a_runs]) for k in ["em", "f1", "sp_em", "sp_f1", "total_tokens_mean"]} if a_runs else None
    if a_runs:
        a_sum = {k: a_ci[k]["mean"] for k in a_ci}
    out = {
        "arm_a_fixed": a_sum,
        "arm_a_runs": a_runs or None,
        "arm_a_ci95": a_ci,
        "note": ("Arm A and Arm B both re-run with llm seeds 0/1/2; deltas are paired per seed. " if a_runs else
                 "Arm A is temperature=0 and was not re-run; 3 repeats are improved Arm B (llm seeds 0/1/2). ")
                + "Same 50 questions. 95% CI is Student-t with df=2.",
        "runs": runs,
        "ci95": ci,
        "cost_usd": 0,
    }
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def fmt(c, pct=False):
        if pct:
            return f"{100*c['mean']:.1f}% [{100*c['low']:.1f}, {100*c['high']:.1f}]"
        return f"{c['mean']:.3f} [{c['low']:.3f}, {c['high']:.3f}]"

    md = []
    if a_runs:
        md.append(f"# ContextCon {args.title}：A/B 各 3 次重复（llama.cpp seed 0/1/2）95% CI")
        md.append("")
        md.append("同一套 50 题（sample seed=0）。A、B 两臂都用 seed 0/1/2 各跑一遍，差值按 seed 配对。区间为 Student-t 95%（df=2）。费用 $0。")
        md.append("")
        md.append(f"| 指标 | A 三次均值 [95% CI] | {args.b_label} 三次均值 [95% CI] |")
        md.append("|---|---:|---:|")
        for lab, k in (("EM", "em"), ("F1", "f1"), ("SP-F1", "sp_f1")):
            md.append(f"| {lab} | {fmt(a_ci[k], True)} | {fmt(ci[k], True)} |")
        md.append(f"| 题均 total tokens | {fmt(a_ci['total_tokens_mean'])} | {fmt(ci['total_tokens_mean'])} |")
    else:
        md.append(f"# ContextCon {args.title}：改进 B 臂 + 3 次重复 95% CI")
        md.append("")
        md.append("同一套 50 题（sample seed=0）。A 臂 temperature=0，沿用 v1 一次结果。B 臂改进后用 llama.cpp seed 0/1/2 各跑一遍。区间为 Student-t 95%（df=2）。费用 $0。")
        md.append("")
        md.append("| 指标 | A（固定） | B 三次均值 [95% CI] |")
        md.append("|---|---:|---:|")
        md.append(f"| EM | {100*a_sum['em']:.1f}% | {fmt(ci['em'], True)} |")
        md.append(f"| F1 | {100*a_sum['f1']:.1f}% | {fmt(ci['f1'], True)} |")
        md.append(f"| SP-F1 | {100*a_sum['sp_f1']:.1f}% | {fmt(ci['sp_f1'], True)} |")
        md.append(f"| 题均 total tokens | {a_sum['total_tokens_mean']:.1f} | {fmt(ci['total_tokens_mean'])} |")
    md.append(f"| token 节省比例 | — | {fmt(ci['token_reduction'], True)} |")
    md.append(f"| F1 差值 ({args.b_label}-A) | — | {fmt(ci['f1_delta'], True)} |")
    md.append(f"| EM 差值 ({args.b_label}-A) | — | {fmt(ci['em_delta'], True)} |")
    if any(r.get("fallback_rate") for r in runs):
        md.append(f"| 回退比例 | — | {fmt(ci['fallback_rate'], True)} |")
    md.append("")
    dest.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print("Wrote", dest, dest.with_suffix(".md"))


if __name__ == "__main__":
    main()
