#!/usr/bin/env python3
"""Render the ContextCon demo video (docs/demo/contextcon_demo.mp4).

Every figure on screen is taken from the output of `python3 make_report.py` or from JSON/JSONL files under
results/. Voice-over text is read from docs/DEMO_SCRIPT.md. Narration uses edge-tts when available
(`pip install edge-tts`, or point EDGE_TTS at the executable); otherwise the video is rendered silent with
burned-in subtitles only.

Usage:  python3 docs/demo/make_video.py
Needs:  Pillow, matplotlib, ffmpeg on PATH; optional edge-tts.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "demo" / "contextcon_demo.mp4"
W, H = 1920, 1080
VOICE = os.environ.get("DEMO_VOICE", "en-US-GuyNeural")
REPO_URL = "https://github.com/whhhh1500/contextcon-public"
FFMPEG_TIMEOUT = 600

BG = (16, 20, 28)
FG = (232, 236, 242)
DIM = (150, 160, 175)
ACCENT = (94, 200, 255)
HL = (255, 200, 60)
GREEN = (110, 220, 140)
RED = (255, 120, 110)
TERM_BG = (12, 12, 14)

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")


def font(size: int, mono: bool = False, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSansMono" if mono else "DejaVuSans"
    if bold:
        name += "-Bold"
    try:
        return ImageFont.truetype(str(FONT_DIR / f"{name}.ttf"), size)
    except OSError:
        return ImageFont.load_default(size)


# ----------------------------------------------------------------------------------------------- data
def run_report() -> str:
    r = subprocess.run([sys.executable, "make_report.py"], cwd=ROOT, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise SystemExit(f"make_report.py failed:\n{r.stdout}\n{r.stderr}")
    return r.stdout


def voiceovers() -> list[tuple[str, str]]:
    txt = (ROOT / "docs" / "DEMO_SCRIPT.md").read_text()
    vo = []
    for line in txt.splitlines():
        m = re.match(r"^\|\s*(\d)\s*\|\s*([^|]+)\|(.+)\|\s*\"(.+)\"\s*\|\s*$", line)
        if m:
            vo.append((int(m.group(1)), m.group(2).strip(), m.group(4).strip()))
    vo.sort()
    assert len(vo) == 8, f"expected 8 voice-over rows, got {len(vo)}"
    return [(t, v) for _, t, v in vo]


def script_secs(timecol: str) -> float:
    m = re.search(r"\((\d+)\s*s\)", timecol)
    return float(m.group(1)) if m else 20.0


def parse_tables(report: str) -> dict[str, list[list[str]]]:
    tables, name = {}, None
    for line in report.splitlines():
        if line.startswith("## Design set"):
            name = "design"
        elif line.startswith("## Holdout set"):
            name = "holdout"
        if line.startswith("|") and name:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            tables.setdefault(name, []).append(cells)
    return tables


def report_lines(report: str, start: str) -> list[str]:
    lines = report.splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith(start))
    return lines[i:]


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


# ---------------------------------------------------------------------------------------- drawing kit
def canvas(bg=BG):
    im = Image.new("RGB", (W, H), bg)
    return im, ImageDraw.Draw(im)


def header(d, idx: int, title: str) -> None:
    d.text((70, 40), f"{idx}/8", font=font(26), fill=DIM)
    d.text((150, 34), title, font=font(40, bold=True), fill=FG)
    d.line((70, 100, W - 70, 100), fill=(50, 60, 75), width=2)


def wrap(text: str, f, width: int) -> list[str]:
    out = []
    for para in text.split("\n"):
        line = ""
        for w in para.split(" "):
            t = (line + " " + w).strip()
            if f.getlength(t) <= width:
                line = t
            else:
                if line:
                    out.append(line)
                line = w
        out.append(line)
    return out


def draw_table(d, rows, x, y, colw, rowh=58, size=26, highlight=(), hl_color=HL, title=None):
    f, fb = font(size), font(size, bold=True)
    if title:
        d.text((x, y), title, font=font(size + 2, bold=True), fill=ACCENT)
        y += rowh
    total = sum(colw)
    for r, row in enumerate(rows):
        yy = y + r * rowh
        if r in highlight:
            d.rectangle((x - 10, yy - 6, x + total, yy + rowh - 12), outline=hl_color, width=3, fill=(48, 42, 20))
        for c, cell in enumerate(row):
            xx = x + sum(colw[:c])
            ff_ = fb if r == 0 or r in highlight else f
            col = DIM if r == 0 else (hl_color if r in highlight else FG)
            if c == 0:
                d.text((xx, yy), cell, font=ff_, fill=col)
            else:
                d.text((xx + colw[c] - 16 - ff_.getlength(cell), yy), cell, font=ff_, fill=col)
        if r == 0:
            d.line((x - 10, yy + rowh - 14, x + total, yy + rowh - 14), fill=(70, 80, 95), width=2)
    return y + len(rows) * rowh


def terminal(lines, title="terminal", size=24, badge=None, x0=60, y0=125, x1=W - 60, y1=890):
    im, d = canvas()
    d.rounded_rectangle((x0, y0, x1, y1), radius=16, fill=TERM_BG, outline=(60, 60, 70), width=2)
    d.rounded_rectangle((x0, y0, x1, y0 + 44), radius=16, fill=(38, 38, 44))
    d.rectangle((x0, y0 + 28, x1, y0 + 44), fill=(38, 38, 44))
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse((x0 + 20 + i * 30, y0 + 13, x0 + 38 + i * 30, y0 + 31), fill=c)
    d.text((x0 + 130, y0 + 9), title, font=font(22), fill=DIM)
    if badge:
        fb = font(24, bold=True)
        bw = fb.getlength(badge) + 36
        d.rounded_rectangle((x1 - bw - 16, y0 + 6, x1 - 16, y0 + 40), radius=8, fill=(150, 40, 40))
        d.text((x1 - bw + 2, y0 + 9), badge, font=fb, fill=(255, 235, 235))
    f = font(size, mono=True)
    lh = int(size * 1.35)
    y = y0 + 62
    for ln in lines:
        txt, col = ln if isinstance(ln, tuple) else (ln, FG)
        d.text((x0 + 26, y), txt, font=f, fill=col)
        y += lh
        if y > y1 - lh:
            break
    return im, d


def subtitle(im: Image.Image, text: str) -> Image.Image:
    im = im.copy()
    d = ImageDraw.Draw(im, "RGBA")
    f = font(34)
    lines = wrap(text, f, W - 300)
    lh = 46
    h = lh * len(lines) + 28
    y = H - h - 24
    d.rectangle((0, y - 6, W, H), fill=(0, 0, 0, 210))
    for i, ln in enumerate(lines):
        d.text(((W - f.getlength(ln)) / 2, y + 8 + i * lh), ln, font=f, fill=(255, 255, 255, 255))
    return im


# ---------------------------------------------------------------------------------------- segments
def seg1():
    im, d = canvas()
    for txt, f, col, y in [("Evidence First", font(96, bold=True), FG, 330),
                           ("Meko as a token budget for multi-agent QA", font(56), ACCENT, 470),
                           ("ContextCon · Theme 08 Token efficiency", font(38), DIM, 580)]:
        d.text(((W - f.getlength(txt)) / 2, y), txt, font=f, fill=col)
    return [im]


def seg2(tables, sample):
    im, d = canvas()
    header(d, 2, "Baseline: three agents re-read everything")
    d.text((70, 130), "Design set (n = 50, seed 0), from make_report.py", font=font(26), fill=DIM)
    draw_table(d, tables["design"], 80, 200, [740, 130, 130, 260, 230, 190], highlight={1, 2})
    ex = sample[0]
    im2, d2 = canvas()
    header(d2, 2, "One HotpotQA question: ten paragraphs, re-read by every agent")
    d2.text((70, 122), "Q: " + ex["question"].strip(), font=font(32, bold=True), fill=ACCENT)
    y = 180
    fs, fb = font(21), font(21, bold=True)
    for k, (title, sents) in enumerate(ex["context"]):
        d2.text((80, y), f"[{k + 1}] {title}", font=fb, fill=HL)
        ln = wrap(" ".join(s.strip() for s in sents), fs, W - 200)[:2]
        for j, l in enumerate(ln):
            d2.text((110, y + 28 + j * 26), l + (" …" if j == len(ln) - 1 else ""), font=fs, fill=FG)
        y += 28 + 26 * len(ln) + 8
        if y > 880:
            break
    return [im, im2]


def seg3(man_design, man_holdout, tmp: Path):
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    fig.patch.set_facecolor(tuple(c / 255 for c in BG))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1920); ax.set_ylim(1080, 0); ax.axis("off")
    ax.text(70, 62, "3/8", color=tuple(c / 255 for c in DIM), fontsize=18, va="center")
    ax.text(150, 62, "Architecture (README diagram)", color=tuple(c / 255 for c in FG), fontsize=29, weight="bold", va="center")
    boxes = {
        "P": (60, 180, 260, 100, "Source paragraphs"),
        "KB": (600, 180, 330, 100, "Meko datapack\nknowledge base"),
        "Q": (60, 400, 260, 100, "Question"),
        "R": (600, 380, 330, 140, "Meko retrieval\nknowledgebase_search /\ncontext_search"),
        "E": (1030, 400, 280, 100, "Numbered evidence\n(title, sent_id)"),
        "C": (1400, 400, 300, 100, "Answerer C\nevidence only, 1 call"),
        "G": (1400, 580, 300, 100, "ans_minp ≥ 0.6 ?"),
        "A1": (1000, 760, 300, 100, "Answer from C\n~630–670 tokens"),
        "D": (1560, 760, 300, 100, "Answerer D\nfull context, 1 call"),
    }
    fc = {"KB": "#1f4e6e", "R": "#1f4e6e", "G": "#5a4a14", "C": "#24502f", "D": "#5a2a2a"}
    for k, (x, y, w, h, label) in boxes.items():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=4,rounding_size=18",
                                    fc=fc.get(k, "#2a3240"), ec="#7fb8e0", lw=2))
        ax.text(x + w / 2, y + h / 2, label, color="white", ha="center", va="center", fontsize=17)

    def pt(k, side):
        x, y, w, h, _ = boxes[k]
        return {"r": (x + w, y + h / 2), "l": (x, y + h / 2), "t": (x + w / 2, y), "b": (x + w / 2, y + h)}[side]

    def arrow(a, b, label=None, pa="r", pb="l", lx=0, ly=-22):
        p1, p2 = pt(a, pa), pt(b, pb)
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=26, color="#cfd8e3", lw=2.2))
        if label:
            ax.text((p1[0] + p2[0]) / 2 + lx, (p1[1] + p2[1]) / 2 + ly, label, color="#ffc83c", ha="center", fontsize=15)

    arrow("P", "KB", "upload once\n(Datapack REST API)", ly=-50)
    arrow("Q", "R")
    arrow("KB", "R", pa="b", pb="t")
    arrow("R", "E")
    arrow("E", "C")
    arrow("C", "G", pa="b", pb="t")
    arrow("G", "A1", "yes", pa="b", pb="t", lx=-30)
    arrow("G", "D", "no", pa="b", pb="t", lx=30)
    ax.add_patch(FancyArrowPatch((1550, 400), (930, 230), connectionstyle="arc3,rad=0.25", arrowstyle="-|>",
                                 mutation_scale=22, color="#8fa0b5", lw=1.8, linestyle="--"))
    ax.text(1300, 215, "track_token_usage, conversation_*", color="#8fa0b5", fontsize=15, ha="center")
    p = tmp / "arch.png"
    fig.savefig(p, dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
    arch = Image.open(p).convert("RGB").resize((W, H))

    im, d = canvas()
    header(d, 3, "Meko datapacks used in the runs")
    d.text((70, 125), "From results/kb_manifest.json and results/v6_holdout/kb_manifest.json", font=font(26), fill=DIM)
    y = 200
    for label, m in [("Design set", man_design), ("Holdout set", man_holdout)]:
        st = m.get("status") or {}
        d.rounded_rectangle((90, y, W - 90, y + 280), radius=18, fill=(26, 34, 46), outline=(70, 100, 130), width=2)
        d.text((130, y + 25), f"{label}: datapack \"{m['name']}\"", font=font(36, bold=True), fill=ACCENT)
        items = [("questions uploaded", f"{m['n']}"), ("document bytes", f"{m['bytes']:,}"),
                 ("chunks processed", f"{st.get('chunks_processed')}"), ("document status", f"{st.get('document_status')}")]
        for i, (k, v) in enumerate(items):
            xx = 130 + (i % 2) * 820
            yy = y + 100 + (i // 2) * 80
            d.text((xx, yy), k, font=font(30), fill=DIM)
            d.text((xx + 400, yy), v, font=font(34, bold=True), fill=HL if k == "chunks processed" else FG)
        y += 320
    return [arch, im]


def seg4(ctx_rows, lp_rows):
    lp = {r["id"]: r for r in lp_rows}
    # Example 1: C correct and confident -> kept. Example 2: C unsure -> gate falls back to D.
    keep = next(r for r in ctx_rows if r["C"]["f1"] == 1.0 and lp[r["id"]]["ans_minp"] >= 0.6 and r["meko_calls"] >= 2)
    fall = next(r for r in ctx_rows if lp[r["id"]]["ans_minp"] < 0.6 and r["D"]["f1"] > r["C"]["f1"])
    frames = []
    for r in (keep, fall):
        p = lp[r["id"]]
        L = [(f"# replayed from log: results/v7_ctxsearch/ctxsearch.jsonl  id={r['id']}", DIM),
             (f"Q: {r['question']}"[:110], ACCENT), ("", FG),
             ("Meko context_search(force_source=\"knowledge_base\"):", FG)]
        for i, m in enumerate(r["meko_log"], 1):
            q = m["query"] if len(m["query"]) <= 66 else m["query"][:63] + "..."
            L.append((f"  [{i}] {q!r:<70} kb_hits={m['kb_hits']} match={m['match_quality']}", FG))
        ev = [l for l in r["evidence"].splitlines()[1:] if l.strip()]
        L.append((f"Numbered evidence ({r['sent_n']} sentences):", FG))
        for l in ev[:7]:
            l = l.strip()
            L.append(("  " + (l if len(l) <= 104 else l[:101] + "..."), HL if l.startswith("[") else (200, 205, 215)))
        if len(ev) > 7:
            L.append((f"  ... ({len(ev) - 7} more lines)", DIM))
        L.append(("", FG))
        good = r["C"]["f1"] >= 0.99
        L.append((f"C answer: {r['C']['answer']!r}   LLM tokens: {r['C']['tok']}   F1 {r['C']['f1']:.2f}   gold: {r['gold']!r}", GREEN if good else RED))
        mp = p["ans_minp"]
        if mp >= 0.6:
            L.append((f"ans_minp = {mp:.3f}  >= 0.6  -> keep C, no fallback", GREEN))
        else:
            L.append((f"ans_minp = {mp:.3f}  < 0.6  -> discard C, one full-context call D", HL))
            L.append((f"D answer: {r['D']['answer']!r}   LLM tokens: {r['D']['tok']}   F1 {r['D']['f1']:.2f}", GREEN))
        L.append(("# ans_minp from results/v8_gate/lp_holdout.jsonl", DIM))
        im, d = terminal(L, title="C on one holdout question", size=24, badge="replayed from log")
        header(d, 4, "One question through C, then the confidence gate")
        frames.append(im)
    return frames


def seg5(report):
    lines = report.splitlines()
    ok = [l for l in lines if l.startswith("OK") or l.startswith("Re-scoring")]
    hold = report_lines(report, "## Holdout set")
    tbl = [l for l in hold if l.startswith("|")][:6]
    boot = [l for l in hold if l.startswith("- ")]
    auc = [l for l in hold if l.startswith("AUC")]
    L1 = [("$ python3 make_report.py", GREEN)] + [(l, GREEN if l.startswith("OK") else FG) for l in ok]
    L1 += [("", FG), (hold[0], ACCENT), ("", FG)] + [(l, FG) for l in tbl]
    im1, d1 = terminal(L1, title="python3 make_report.py", size=25)
    header(d1, 5, "Every number, rebuilt from the per-question logs (no API calls)")
    L2 = [(hold[0], ACCENT), ("", FG)]
    L2 += [(l, HL if (l.startswith("| C: ") or l.startswith("| C″")) else FG) for l in tbl]
    L2 += [("", FG), ("Paired bootstrap of F1 differences on the holdout (10k resamples, 95% CI):", FG)]
    L2 += [(l, HL if l.startswith("- C″ − D") else FG) for l in boot]
    L2 += [("", FG)] + [(l, FG) for l in auc]
    im2, d2 = terminal(L2, title="python3 make_report.py  (holdout section)", size=25)
    header(d2, 5, "Holdout results (n = 30)")
    return [im1, im2]


def seg6(tables):
    im, d = canvas()
    header(d, 6, "Design set vs holdout")
    des, hol = tables["design"], tables["holdout"]
    cw = [680, 120, 120, 250, 200, 160]
    hl_des = {i for i, r in enumerate(des) if r[0].startswith("C″")}
    hl_hol = {i for i, r in enumerate(hol) if r[0].startswith("C″")}
    y = draw_table(d, des, 110, 125, cw, rowh=50, size=24, highlight=hl_des,
                   title="Design set (n = 50) — in-sample, threshold chosen here")
    draw_table(d, hol, 110, y + 30, cw, rowh=50, size=24, highlight=hl_hol, hl_color=ACCENT,
               title="Holdout set (n = 30) — evaluated once, rule frozen")
    return [im]


def seg7():
    mc = ROOT / "meko_client.py"
    rc = ROOT / "results" / "v7_ctxsearch" / "run_ctxsearch.py"
    msrc = mc.read_text().splitlines()
    a = next(i for i, l in enumerate(msrc, 1) if l.startswith("class MekoQuotaError"))
    b = next(i for i, l in enumerate(msrc, 1) if "def call_tool(" in l)
    rsrc = rc.read_text().splitlines()
    c = next(i for i, l in enumerate(rsrc, 1) if "def cs(query)" in l)
    frames = []
    for src, rng, ttl in [(msrc, [(a, a + 8), (b, b + 7)], "meko_client.py"),
                          (rsrc, [(c, c + 7)], "results/v7_ctxsearch/run_ctxsearch.py")]:
        L = []
        for x, y in rng:
            L += [f"{i:>4}  {src[i - 1]}" for i in range(x, y + 1)] + ["  ..."]
        colored = []
        for l in L[:-1]:
            col = HL if ("MekoQuotaError" in l or "force_source" in l or "context_search" in l) else FG
            if '"""' in l:
                col = (140, 180, 140)
            colored.append((l if len(l) <= 104 else l[:101] + "...", col))
        im, d = terminal(colored, title=ttl, size=26)
        header(d, 7, "Fail loudly on quota errors; holdout runs on context_search")
        frames.append(im)
    return frames


def seg8():
    im, d = canvas()
    for txt, f, col, y in [("Evidence First", font(80, bold=True), FG, 230),
                           (REPO_URL, font(52), ACCENT, 380),
                           ("Reproduce every number:  python3 make_report.py", font(40, mono=True), GREEN, 500),
                           ("Laptop CPU · zero API cost", font(36), FG, 600),
                           ("Limitations: 1.5B local model, n = 50 / 30", font(36), DIM, 670)]:
        d.text(((W - f.getlength(txt)) / 2, y), txt, font=f, fill=col)
    return [im]


# ---------------------------------------------------------------------------------------- audio
def tts(text: str, out: Path) -> bool:
    exe = shutil.which("edge-tts") or os.environ.get("EDGE_TTS")
    cmd = [exe] if exe else [sys.executable, "-m", "edge_tts"]
    try:
        r = subprocess.run(cmd + ["--voice", VOICE, "--rate=-4%", "--text", text, "--write-media", str(out)],
                           capture_output=True, timeout=120)
        return r.returncode == 0 and out.exists() and out.stat().st_size > 1000
    except Exception:
        return False


def duration(p: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                       capture_output=True, text=True, timeout=60)
    return float(r.stdout.strip())


def sentences(text: str) -> list[str]:
    out = []
    for p in re.split(r"(?<=[.?!])\s+", text):
        if len(p) > 110 and ", " in p:
            mid = p.find(", ", len(p) // 3)
            out += [p[:mid + 1], p[mid + 2:]]
        else:
            out.append(p)
    return [p for p in out if p]


def ff(args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True, timeout=FFMPEG_TIMEOUT)


# ---------------------------------------------------------------------------------------- main
def main() -> None:
    report = run_report()
    tables = parse_tables(report)
    vo = voiceovers()
    sample = json.loads((ROOT / "data" / "hotpot_sample50.json").read_text())
    ctx_rows = load_jsonl(ROOT / "results" / "v7_ctxsearch" / "ctxsearch.jsonl")
    lp_rows = load_jsonl(ROOT / "results" / "v8_gate" / "lp_holdout.jsonl")
    man_d = json.loads((ROOT / "results" / "kb_manifest.json").read_text())
    man_d.setdefault("name", json.loads((ROOT / "results" / "datapack.json").read_text()).get("name", "design"))
    man_h = json.loads((ROOT / "results" / "v6_holdout" / "kb_manifest.json").read_text())

    tmp = Path(tempfile.mkdtemp(prefix="ctxdemo_"))
    segs = [seg1(), seg2(tables, sample), seg3(man_d, man_h, tmp), seg4(ctx_rows, lp_rows), seg5(report),
            seg6(tables), seg7(), seg8()]

    lead, tail = 0.6, 0.9
    voiced = None
    concat, audio_parts, total = [], [], 0.0
    for k, ((timecol, text), frames) in enumerate(zip(vo, segs), 1):
        a = tmp / f"vo{k}.mp3"
        ok = voiced is not False and tts(text, a)
        if voiced is None:
            voiced = ok
            if not ok:
                print("edge-tts unavailable: rendering silent video with subtitles")
        adur = duration(a) if ok else len(text.split()) / 2.6
        seg_dur = round(max(adur + lead + tail, min(script_secs(timecol), adur + 6.0)), 2)
        subs = sentences(text)
        chars = sum(len(s) for s in subs)
        bounds, t = [], lead
        for s in subs:
            dt = adur * len(s) / chars
            bounds.append([t, t + dt, s]); t += dt
        bounds[0][0] = 0.0
        bounds[-1][1] = seg_dur
        nf = len(frames)
        cuts = sorted({0.0, seg_dur, *[round(seg_dur * i / nf, 3) for i in range(1, nf)], *[round(b[0], 3) for b in bounds]})
        for i in range(len(cuts) - 1):
            t0, t1 = cuts[i], cuts[i + 1]
            if t1 - t0 < 0.04:
                continue
            fi = min(int((t0 + 1e-3) / seg_dur * nf), nf - 1)
            s = next((b[2] for b in bounds if b[0] <= t0 + 1e-3 < b[1]), bounds[-1][2])
            p = tmp / f"f{k:02d}_{i:03d}.png"
            subtitle(frames[fi], s).save(p, compress_level=1)
            concat.append((p, t1 - t0))
        wav = tmp / f"a{k}.wav"
        if ok:
            ff(["-i", str(a), "-af", f"adelay={int(lead * 1000)}:all=1,apad", "-t", f"{seg_dur}", "-ar", "48000", "-ac", "1", str(wav)])
        else:
            ff(["-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-t", f"{seg_dur}", str(wav)])
        audio_parts.append(wav)
        total += seg_dur
        print(f"segment {k}: {seg_dur:6.2f}s  (voice {adur:5.2f}s, visuals {nf})")
    print(f"total {total:.1f}s")
    if total > 300:
        raise SystemExit("video would exceed 5:00")

    lst = tmp / "frames.txt"
    with lst.open("w") as fh:
        for p, dur in concat:
            fh.write(f"file '{p}'\nduration {dur:.3f}\n")
        fh.write(f"file '{concat[-1][0]}'\n")
    alst = tmp / "audio.txt"
    alst.write_text("".join(f"file '{p}'\n" for p in audio_parts))
    vid = tmp / "video.mp4"
    ff(["-f", "concat", "-safe", "0", "-i", str(lst), "-vf", "fps=30,format=yuv420p",
        "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-tune", "stillimage", "-threads", "2", str(vid)])
    aud = tmp / "audio.wav"
    ff(["-f", "concat", "-safe", "0", "-i", str(alst), "-c", "copy", str(aud)])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ff(["-i", str(vid), "-i", str(aud), "-map", "0:v", "-map", "1:a", "-c:v", "copy",
        "-c:a", "aac", "-b:a", "128k" if voiced else "32k", "-shortest", "-movflags", "+faststart", "-threads", "2", str(OUT)])
    print(f"wrote {OUT.relative_to(ROOT)}  {OUT.stat().st_size / 1e6:.1f} MB  {duration(OUT):.1f}s  "
          f"voice={'edge-tts ' + VOICE if voiced else 'none (subtitles only)'}")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
