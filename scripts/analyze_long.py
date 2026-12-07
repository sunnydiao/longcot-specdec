"""
Offline analysis of long chain-of-thought speculative decoding runs.

Maps the acceptance length in SGLang "Decode batch" log lines (concurrency 1) to individual problems, adds
text statistics from the saved outputs, and reports:
  [1] acceptance by position: all problems vs fixed cohorts (problems that reach 20K and 28K tokens)
  [2] half-split paired test (second half - first half of each problem), with repetition filters
  [3] long-problem paired test: first 8K vs 20K+ of the same problem, absolute and relative change
  [4] within-problem slope of acceptance vs position (problem fixed effects), bootstrap CI over problems
  [5] within-problem correlations with repetition and far-copy rates (4K and 8K thresholds)
  [6] repetition / far-copy by position, and how many outputs hit the length cap

Usage:
    python analyze_long.py --log sglang_tengyunw_aime30.log --tag aime30_tengyunw --seg 4096
    # several logs from one run (e.g. a restart), in time order:
    python analyze_long.py --log a.log b.log --tag aime30_tengyunw

Mapping: at concurrency 1, a drop in the logged #token marks a new request. Requests shorter than
--min-tokens (warm-up, rejected requests) are dropped; the rest are paired in order with the records of the
same tag in bench_long.jsonl, and the pairing is checked by length.
"""
import argparse
import json
import math
import random
import re
from collections import defaultdict

PAT = re.compile(r"#running-req:\s*(\d+),\s*#token:\s*(\d+)")
ACC = re.compile(r"accept len:\s*([\d.]+)")
TPS = re.compile(r"gen throughput \(token/s\):\s*([\d.]+)")


def split_requests(paths, min_tokens):
    reqs, cur, last = [], [], -1
    for path in paths:
        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                if "Decode batch" not in line:
                    continue
                m, a, t = PAT.search(line), ACC.search(line), TPS.search(line)
                if not m or not a or int(m[1]) != 1:
                    continue
                ntok = int(m[2])
                if ntok < last:
                    reqs.append(cur)
                    cur = []
                cur.append((ntok, float(a[1]), float(t[1]) if t else 0.0))
                last = ntok
        reqs.append(cur)
        cur, last = [], -1
    return [r for r in reqs if r and r[-1][0] >= min_tokens]


def ngram_metrics(ids, seg, n=16, fars=(4096, 8192)):
    """Per segment: repeat = share of n-grams seen earlier in the output;
    far_D = share whose most recent earlier occurrence is more than D tokens back."""
    last_pos = {}
    out = defaultdict(lambda: [0, 0] + [0] * len(fars))
    for k in range(0, max(0, len(ids) - n + 1)):
        g = tuple(ids[k:k + n])
        b = (k // seg) * seg
        out[b][0] += 1
        p = last_pos.get(g)
        if p is not None:
            out[b][1] += 1
            for j, D in enumerate(fars):
                if k - p > D:
                    out[b][2 + j] += 1
        last_pos[g] = k
    res = {}
    for b, v in out.items():
        if v[0]:
            d = {"repeat": v[1] / v[0]}
            for j, D in enumerate(fars):
                d[f"far{D // 1024}k"] = v[2 + j] / v[0]
            res[b] = d
    return res


def mean(x):
    x = list(x)
    return sum(x) / len(x) if x else float("nan")


def boot_ci(x, reps=5000, seed=0):
    if len(x) < 2:
        return float("nan"), float("nan")
    rnd = random.Random(seed)
    ms = sorted(mean([rnd.choice(x) for _ in x]) for _ in range(reps))
    return ms[int(0.025 * reps)], ms[int(0.975 * reps)]


def pearson(x, y):
    if len(x) < 3:
        return float("nan")
    mx, my = mean(x), mean(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else float("nan")


def fe_slope(groups):
    """Within-problem OLS slope of acceptance on position: demean both inside each problem, then pool."""
    num = den = 0.0
    for rs in groups:
        if len(rs) < 2:
            continue
        mx, my = mean(r["pos"] for r in rs), mean(r["accept"] for r in rs)
        for r in rs:
            num += (r["pos"] - mx) * (r["accept"] - my)
            den += (r["pos"] - mx) ** 2
    return num / den if den else float("nan")


def fe_slope_ci(groups, reps=2000, seed=0):
    groups = [g for g in groups if len(g) >= 2]
    if len(groups) < 3:
        return float("nan"), float("nan")
    rnd = random.Random(seed)
    s = sorted(fe_slope([rnd.choice(groups) for _ in groups]) for _ in range(reps))
    s = [v for v in s if not math.isnan(v)]
    return s[int(0.025 * len(s))], s[int(0.975 * len(s)) - 1]


def load_encoder(path):
    """Prefer the lightweight `tokenizers` package (no torch import, low memory); fall back to transformers."""
    import os
    try:
        from tokenizers import Tokenizer
        t = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
        return lambda text: t.encode(text, add_special_tokens=False).ids
    except Exception as e:
        print(f"(tokenizers unavailable: {e}; falling back to transformers)")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(path)
        return lambda text: tok.encode(text, add_special_tokens=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", nargs="+", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="bench_long.jsonl")
    ap.add_argument("--seg", type=int, default=4096)
    ap.add_argument("--tokenizer", default="/root/autodl-tmp/models/Qwen3-8B")
    ap.add_argument("--min-tokens", type=int, default=1000)
    ap.add_argument("--repeat-cuts", default="0.2,0.1,0.05", help="repetition thresholds for filtered results")
    ap.add_argument("--early", type=int, default=8192, help="[3] early window: segments starting below this")
    ap.add_argument("--late", type=int, default=20480, help="[3] late window: segments starting at or above this")
    ap.add_argument("--save", default="", help="write per (problem, segment) rows to this jsonl")
    a = ap.parse_args()
    cuts = [float(c) for c in a.repeat_cuts.split(",") if c]

    recs = [r for r in map(json.loads, open(a.out, encoding="utf-8")) if r.get("tag") == a.tag]
    reqs = split_requests(a.log, a.min_tokens)
    print(f"requests in log: {len(reqs)}; records with tag={a.tag}: {len(recs)}")
    if len(reqs) != len(recs):
        print("COUNT MISMATCH: check that all logs are given and no other experiment is mixed in.")

    encode = load_encoder(a.tokenizer)

    rows, bad = [], 0
    for req, rec in zip(reqs, recs):
        if abs(req[-1][0] - rec["tokens"]) > 3000:
            bad += 1
            print(f"  WARNING: problem {rec['problem']} length mismatch (log {req[-1][0]}, record {rec['tokens']}); skipped")
            continue
        ids = encode(open(rec["text_file"], encoding="utf-8").read())
        tm = ngram_metrics(ids, a.seg)
        acc, thr = defaultdict(list), defaultdict(list)
        for ntok, al, tps in req:
            acc[(ntok // a.seg) * a.seg].append(al)
            thr[(ntok // a.seg) * a.seg].append(tps)
        for b in sorted(acc):
            m = tm.get(b, {"repeat": float("nan"), "far4k": float("nan"), "far8k": float("nan")})
            rows.append({"problem": rec["problem"], "seg": b, "pos": (b + a.seg / 2) / 1000.0,
                         "accept": mean(acc[b]), "n": len(acc[b]), "tps": mean(thr[b]), **m, "total": rec["tokens"],
                         "capped": bool(rec.get("hit_max_tokens"))})
    if bad:
        print(f"{bad} problems skipped for length mismatch")
    if a.save:
        with open(a.save, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_p = defaultdict(list)
    for r in rows:
        by_p[r["problem"]].append(r)
    for rs in by_p.values():
        rs.sort(key=lambda r: r["seg"])
    segs = sorted({r["seg"] for r in rows})

    def cohort(start):
        return {p for p, rs in by_p.items() if rs[-1]["seg"] >= start}

    c20, c28 = cohort(20480), cohort(28672)

    print("\n[1] Acceptance by position (problem-weighted). Cohort20 = problems with a segment starting at >=20480;"
          " Cohort28 = starting at >=28672.")
    print(f"    Cohort20: {len(c20)} problems; Cohort28: {len(c28)} problems")
    print(f"{'position':>13} | {'all':>5} {'n':>3} | {'coh20':>5} {'n':>3} | {'coh28':>5} {'n':>3}")
    for b in segs:
        def col(ps):
            v = [r["accept"] for r in rows if r["seg"] == b and (ps is None or r["problem"] in ps)]
            return mean(v), len(v)
        (m0, n0), (m1, n1), (m2, n2) = col(None), col(c20), col(c28)
        print(f"{b:>6}-{b + a.seg:<6} | {m0:>5.2f} {n0:>3} | {m1:>5.2f} {n1:>3} | {m2:>5.2f} {n2:>3}")

    def keep(rs, cut):
        return [r for r in rs if cut is None or not (r["repeat"] > cut)]

    print("\n[2] Half split: second half - first half of each problem (mean, bootstrap 95% CI, #problems lower)")
    for cut in [None] + cuts:
        d = []
        for rs in by_p.values():
            rs = keep(rs, cut)
            if len(rs) < 2:
                continue
            h = len(rs) // 2
            d.append(mean(r["accept"] for r in rs[len(rs) - h:]) - mean(r["accept"] for r in rs[:h]))
        lo, hi = boot_ci(d)
        name = "all segments" if cut is None else f"repeat <= {cut}"
        print(f"    {name:>15}: n={len(d):>2}  {mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]  lower in {sum(x < 0 for x in d)}/{len(d)}")

    print(f"\n[3] Long problems only: late window (>= {a.late}) - early window (< {a.early}) of the same problem")
    for cut in [None] + cuts:
        d, rel = [], []
        for rs in by_p.values():
            rs = keep(rs, cut)
            e = [r["accept"] for r in rs if r["seg"] < a.early]
            l = [r["accept"] for r in rs if r["seg"] >= a.late]
            if e and l:
                d.append(mean(l) - mean(e))
                rel.append(mean(l) / mean(e) - 1)
        lo, hi = boot_ci(d)
        rlo, rhi = boot_ci(rel)
        name = "all segments" if cut is None else f"repeat <= {cut}"
        print(f"    {name:>15}: n={len(d):>2}  abs {mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]  "
              f"rel {100 * mean(rel):+.1f}% [{100 * rlo:+.1f}%, {100 * rhi:+.1f}%]  lower in {sum(x < 0 for x in d)}/{len(d)}")

    print("\n[4] Within-problem slope of acceptance per 10K tokens (problem fixed effects; bootstrap over problems)")
    for label, ps in (("all problems", None), ("Cohort20", c20)):
        for cut in [None] + cuts:
            groups = [keep(rs, cut) for p, rs in by_p.items() if ps is None or p in ps]
            s = fe_slope(groups)
            lo, hi = fe_slope_ci(groups)
            name = "all segments" if cut is None else f"repeat <= {cut}"
            print(f"    {label:>12}, {name:>15}: {10 * s:+.3f} [{10 * lo:+.3f}, {10 * hi:+.3f}]  ({len([g for g in groups if len(g) >= 2])} problems)")

    print("\n[5] Within-problem correlations (each problem demeaned)")
    xs = defaultdict(list)
    for rs in by_p.values():
        rs = [r for r in rs if not math.isnan(r["repeat"])]
        if len(rs) < 2:
            continue
        mu = {k: mean(r[k] for r in rs) for k in ("accept", "pos", "repeat", "far4k", "far8k")}
        for r in rs:
            for k in mu:
                xs[k].append(r[k] - mu[k])
    print(f"    samples: {len(xs['accept'])} (problem, segment)")
    for k, note in (("pos", "position"), ("repeat", "repetition"), ("far4k", "far-copy > 4K"), ("far8k", "far-copy > 8K")):
        print(f"    accept vs {note:>14}: r = {pearson(xs[k], xs['accept']):+.3f}")

    print("\n[6] Repetition and far-copy by position (problem-weighted)")
    for b in segs:
        rs = [r for r in rows if r["seg"] == b and not math.isnan(r["repeat"])]
        print(f"    {b:>6}-{b + a.seg:<6} repeat {mean(r['repeat'] for r in rs):.3f}  far>4K {mean(r['far4k'] for r in rs):.3f}"
              f"  far>8K {mean(r['far8k'] for r in rs):.3f}  max far>4K {max(r['far4k'] for r in rs):.3f}  ({len(rs)} problems)")
    capped = [p for p, rs in by_p.items() if rs[0]["capped"]]
    print(f"    outputs that hit the length cap: {len(capped)}/{len(by_p)}  problems: {sorted(capped)}")


if __name__ == "__main__":
    main()
