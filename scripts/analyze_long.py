"""
长思维链投机解码的离线分析：把服务日志里的接受长度对应到每一道题，再结合保存下来的全文，回答三个问题：
  1. 同一道题内部，后段的接受长度是否比前段低？（排除"后段只剩难题"的样本构成干扰）
  2. 去掉重复段之后，衰减是否还在？
  3. 一段文字里"抄写远处内容"的比例越高，接受长度是否越低？（检验距离定律）

用法：
    python analyze_long.py --log sglang_tengyunw_aime30.log --tag aime30_tengyunw --seg 4096
    # 多个日志（例如中途断过、分几次跑的）按时间顺序依次给出：
    python analyze_long.py --log a.log b.log --tag aime30_tengyunw

依赖：transformers（分词器）。并发必须为 1，日志用 tee 保存。

对应方法：并发为 1 时，日志里每当 #token 突然变小，就是开始了一道新题。脚本按出现顺序切分出每个请求，
丢掉太短的请求（热身用的 1+1=?、被服务端拒绝的请求），再按顺序和 bench_long.jsonl 里同一 tag 的记录配对，
并用长度核对配对是否正确。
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


# ---------- 1. 从日志切出每个请求 ----------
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
                if ntok < last:  # 位置变小 = 新的请求
                    reqs.append(cur)
                    cur = []
                cur.append((ntok, float(a[1]), float(t[1]) if t else 0.0))
                last = ntok
        # 不同日志文件之间也视为新请求
        reqs.append(cur)
        cur, last = [], -1
    return [r for r in reqs if r and r[-1][0] >= min_tokens]


# ---------- 2. 文本指标 ----------
def ngram_metrics(ids, seg, n=16, far=8192):
    """对每一段（seg 个 token）统计：
    repeat：这一段的 n-gram 有多少比例在更早的位置出现过（重复/抄写的总比例）
    far：其中"最近一次出现在 far 个 token 之前，且最近 far 个 token 内没有出现"的比例（远距离抄写）"""
    last_pos = {}
    out = defaultdict(lambda: [0, 0, 0])  # 段起点 -> [n-gram 数, 重复数, 远距离抄写数]
    for k in range(0, max(0, len(ids) - n + 1)):
        g = tuple(ids[k:k + n])
        b = (k // seg) * seg
        out[b][0] += 1
        p = last_pos.get(g)
        if p is not None:
            out[b][1] += 1
            if k - p > far:
                out[b][2] += 1
        last_pos[g] = k
    return {b: {"repeat": v[1] / v[0], "far": v[2] / v[0]} for b, v in out.items() if v[0]}


# ---------- 3. 统计工具 ----------
def mean(x):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", nargs="+", required=True, help="SGLang 服务日志，多个时按时间顺序给出")
    ap.add_argument("--tag", required=True, help="bench_long.jsonl 里对应的 tag")
    ap.add_argument("--out", default="bench_long.jsonl")
    ap.add_argument("--seg", type=int, default=4096)
    ap.add_argument("--tokenizer", default="/root/autodl-tmp/models/Qwen3-8B")
    ap.add_argument("--min-tokens", type=int, default=1000, help="短于这个长度的请求视为热身或失败请求，丢掉")
    ap.add_argument("--repeat-cut", type=float, default=0.2, help="重复率高于这个值的段视为重复段")
    ap.add_argument("--far", type=int, default=8192, help="远距离抄写的距离阈值（token）")
    ap.add_argument("--save", default="", help="把每道题每一段的明细存成 jsonl，方便画图")
    a = ap.parse_args()

    recs = [r for r in map(json.loads, open(a.out, encoding="utf-8")) if r.get("tag") == a.tag]
    reqs = split_requests(a.log, a.min_tokens)
    print(f"日志里切出 {len(reqs)} 个请求；bench_long.jsonl 里 tag={a.tag} 有 {len(recs)} 条记录")
    if len(reqs) != len(recs):
        print("数量对不上：请检查是否漏给了某个日志，或日志里混进了别的实验。以下只按顺序配对前面能对上的部分。")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)

    rows, bad = [], 0
    for req, rec in zip(reqs, recs):
        # 核对长度：日志最后的位置 ≈ 题目长度 + 生成长度，误差主要来自题目长度和日志打印间隔
        if abs(req[-1][0] - rec["tokens"]) > 3000:
            bad += 1
            print(f"  警告：第 {rec['problem']} 题长度对不上（日志 {req[-1][0]}，记录 {rec['tokens']}），跳过")
            continue
        text = open(rec["text_file"], encoding="utf-8").read()
        ids = tok.encode(text, add_special_tokens=False)
        tm = ngram_metrics(ids, a.seg, far=a.far)
        acc = defaultdict(list)
        for ntok, al, _ in req:
            acc[(ntok // a.seg) * a.seg].append(al)
        for b in sorted(acc):
            m = tm.get(b, {"repeat": float("nan"), "far": float("nan")})
            rows.append({"problem": rec["problem"], "seg": b, "accept": mean(acc[b]), "n": len(acc[b]),
                         "repeat": m["repeat"], "far": m["far"], "total": rec["tokens"]})
    if bad:
        print(f"共 {bad} 道题因长度对不上被跳过")
    if a.save:
        with open(a.save, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_p = defaultdict(list)
    for r in rows:
        by_p[r["problem"]].append(r)

    # ---- 结果 1：所有题混在一起（和 parse_accept_log 的口径一致）vs 固定一组长题 ----
    print(f"\n【1】按位置的接受长度：全部题 vs 只看写到 24K 以上的题（固定样本，排除样本构成变化）")
    long_ps = {p for p, rs in by_p.items() if max(r["seg"] for r in rs) >= 24576 - a.seg}
    print(f"    写到 24K 以上的题：{len(long_ps)} 道")
    print(f"{'位置':>13} | {'全部题':>7} {'题数':>4} | {'固定长题':>7} {'题数':>4}")
    for b in sorted({r["seg"] for r in rows}):
        all_ = [r["accept"] for r in rows if r["seg"] == b]
        fix = [r["accept"] for r in rows if r["seg"] == b and r["problem"] in long_ps]
        print(f"{b:>6}-{b + a.seg:<6} | {mean(all_):>8.2f} {len(all_):>4} | {mean(fix):>9.2f} {len(fix):>4}")

    # ---- 结果 2：同一道题内部，前半 vs 后半 ----
    def paired(filter_repeat):
        diffs = []
        for p, rs in by_p.items():
            rs = [r for r in rs if not (filter_repeat and r["repeat"] > a.repeat_cut)]
            if len(rs) < 2:
                continue
            rs.sort(key=lambda r: r["seg"])
            h = len(rs) // 2
            first = mean([r["accept"] for r in rs[:h]])
            second = mean([r["accept"] for r in rs[len(rs) - h:]])
            diffs.append(second - first)
        return diffs

    print(f"\n【2】同一道题内部：后半段 − 前半段的接受长度（负数 = 后段更低）")
    for name, fr in (("全部段", False), (f"去掉重复率 > {a.repeat_cut} 的段", True)):
        d = paired(fr)
        lo, hi = boot_ci(d)
        neg = sum(1 for x in d if x < 0)
        print(f"    {name}：{len(d)} 道题，平均差 {mean(d):+.3f}（95% 区间 {lo:+.3f} ~ {hi:+.3f}），"
              f"{neg}/{len(d)} 道题后段更低")

    # ---- 结果 3：重复和远距离抄写与接受长度的关系（题内去均值，排除题目难度差异）----
    print(f"\n【3】题内相关：每道题先减去自己的平均值，再看各段指标和接受长度的相关系数")
    xs_r, xs_f, xs_pos, ys = [], [], [], []
    for p, rs in by_p.items():
        rs = [r for r in rs if not math.isnan(r["repeat"])]
        if len(rs) < 2:
            continue
        ma, mr, mf = mean([r["accept"] for r in rs]), mean([r["repeat"] for r in rs]), mean([r["far"] for r in rs])
        mp = mean([r["seg"] for r in rs])
        for r in rs:
            ys.append(r["accept"] - ma)
            xs_r.append(r["repeat"] - mr)
            xs_f.append(r["far"] - mf)
            xs_pos.append(r["seg"] - mp)
    print(f"    样本：{len(ys)} 个（题, 段）")
    print(f"    接受长度 vs 位置：           r = {pearson(xs_pos, ys):+.3f}")
    print(f"    接受长度 vs 重复率：         r = {pearson(xs_r, ys):+.3f}   （正数 = 重复越多接受长度越高，即虚高）")
    print(f"    接受长度 vs 远距离抄写比例：  r = {pearson(xs_f, ys):+.3f}   （距离定律预期为负数）")

    print(f"\n【附】各位置的平均重复率和远距离抄写比例（全部题）")
    for b in sorted({r["seg"] for r in rows}):
        rs = [r for r in rows if r["seg"] == b and not math.isnan(r["repeat"])]
        print(f"    {b:>6}-{b + a.seg:<6} 重复率 {mean([r['repeat'] for r in rs]):.3f}   "
              f"远距离抄写 {mean([r['far'] for r in rs]):.3f}   ({len(rs)} 道题)")


if __name__ == "__main__":
    main()
