"""
长思维链测速：逐条发送较难的数学题，让模型生成到 ~16K token，
用流式输出记录生成时间，按位置分段统计速度（tok/s）。

用法（服务端需已启动，且一次只跑这一个脚本，保证并发为 1）：
    python bench_long.py --tag eagle3_angelslim
    python bench_long.py --tag baseline --n 2
结果追加写入 bench_long.jsonl；加 --force-len 30000 可开启预算强制，让输出超过 2 万 token。
每道题的完整输出存到 long_outputs/，每段额外给出"重复率"。用 --report 汇总各 tag 的分段速度：
    python bench_long.py --report
"""
import argparse
import json
import sys
import os
import time
from collections import defaultdict


def repeat_rate(ids, start, end, n=16):
    """[start, end) 这一段里，有多少比例的 n-gram 在它之前（整段文本更早的位置）已经出现过。
    数值高说明模型在重复前面的内容（循环、反复验算的套话等）。"""
    seen = set()
    for k in range(0, max(0, start - n + 1)):
        seen.add(tuple(ids[k:k + n]))
    hit = total = 0
    for k in range(start, max(start, end - n + 1)):
        g = tuple(ids[k:k + n])
        total += 1
        if g in seen:
            hit += 1
        seen.add(g)
    return round(hit / total, 3) if total else None

PROBLEMS = [
    "Find the number of ordered pairs (a, b) of integers with 1 <= a, b <= 200 such that a^2 + b^2 is divisible by 65. Reason step by step and double-check your count.",
    "Let S be the set of positive integers n <= 2026 such that n^2 + 2n + 7 is divisible by 11 or by 13. Find |S|. Verify your answer carefully.",
    "A regular 12-gon is inscribed in a circle of radius 1. Compute the sum of the squares of the lengths of all its sides and diagonals. Show all steps and verify.",
    "How many 10-digit strings of 0s and 1s contain no three consecutive 1s and no two consecutive 0s? Derive a recurrence, compute it, and verify by an independent method.",
    "Find all real solutions of the system x + y + z = 6, xy + yz + zx = 9, xyz = 2, and compute the sum of the cubes of all distinct values that x can take. Check every case.",
    "Let f(n) be the number of ways to write n as an ordered sum of 1s, 2s and 3s where no two consecutive summands are equal. Compute f(1) through f(20) and give f(20). Double-check with a second method.",
]


def load_problems(path):
    """读取题目文件：.jsonl（每行一个 JSON，取 problem/question/Problem 字段）或 .txt（每行一道题）。"""
    probs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if path.endswith(".jsonl"):
                r = json.loads(line)
                q = r.get("problem") or r.get("question") or r.get("Problem") or r.get("Question")
                if q:
                    probs.append(q.strip() + "\nPlease reason step by step, and put your final answer within \\boxed{}.")
            else:
                probs.append(line)
    return probs


def stream_pieces(client, tok, q, args, stats):
    """逐段产出模型生成的文字。
    默认：普通的 chat 接口，模型想结束就结束。
    --force-len N：预算强制（budget forcing）。用 completions 接口手动拼思考模式的提示词，
    遇到 </think>（模型想结束思考）时，如果思考还不到 N 个 token，就补上一句 "Wait" 让它继续想，
    直到达到 N 个 token、写满 --max-tokens，或强制次数达到 --max-forces。
    续写时前缀相同，SGLang 的前缀缓存会复用已算好的 KV，不会重新计算整段上下文。"""
    prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=True)
    # 输入 + 输出不能超过上下文长度：题目越长，能生成的就越少。
    # 留 64 个 token 余量：本地分词和服务端套模板后的长度会差几十个 token
    budget = min(args.max_tokens, args.context_len - len(tok.encode(prompt, add_special_tokens=False)) - 64)
    stats["budget"] = budget
    if not args.force_len:
        stream = client.chat.completions.create(
            model=args.model, messages=[{"role": "user", "content": q}],
            max_tokens=budget, temperature=args.temperature, stream=True)
        for chunk in stream:
            if not chunk.choices:
                continue
            d = chunk.choices[0].delta
            yield (getattr(d, "reasoning_content", None) or "") + (d.content or "")
        return

    gen = ""
    while True:
        used = len(tok.encode(gen, add_special_tokens=False))
        remaining = budget - used
        if remaining <= 16:
            break
        stream = client.completions.create(
            model=args.model, prompt=prompt + gen, max_tokens=remaining,
            temperature=args.temperature, stream=True, stop=["</think>"])
        finish = None
        for chunk in stream:
            if not chunk.choices:
                continue
            c = chunk.choices[0]
            t = c.text or ""
            if t:
                gen += t
                yield t
            if c.finish_reason:
                finish = c.finish_reason
        if finish == "length":
            break
        used = len(tok.encode(gen, add_special_tokens=False))
        if used >= args.force_len or stats["forced"] >= args.max_forces:
            break
        gen += args.wait_text
        stats["forced"] += 1
        yield args.wait_text


def run(args):
    from openai import OpenAI
    from transformers import AutoTokenizer

    problems = load_problems(args.problems) if args.problems else PROBLEMS
    if args.ids:  # 指定题号（从 0 开始），例如 --ids 3,10,17
        idx = [int(x) for x in args.ids.split(",")]
    else:
        idx = list(range(args.start, min(args.start + args.n, len(problems))))
    print(f"本次测试 {len(idx)} 道题")

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    client = OpenAI(base_url=args.url, api_key="none")
    client.chat.completions.create(model=args.model, messages=[{"role": "user", "content": "1+1=?"}], max_tokens=32)

    for i in idx:
        q = problems[i]
        stats = {"forced": 0}
        t0 = time.perf_counter()
        first_t, n_tok, marks, pieces = None, 0, [], []  # marks: (累计 token 数, 时间)
        try:
            for text in stream_pieces(client, tok, q, args, stats):
                if not text:
                    continue
                pieces.append(text)
                now = time.perf_counter()
                if first_t is None:
                    first_t = now
                n_tok += len(tok.encode(text, add_special_tokens=False))  # 按片段分词，边界处有少量误差
                marks.append((n_tok, now - first_t))
        except Exception as e:  # 一道题出错不影响后面的题
            print(f"[{args.tag}] 第 {i + 1} 题出错，跳过：{e}", flush=True)
            continue

        # 按位置分段（每 seg 个 token 一段）计算速度
        segs, start_tok, start_t, j = [], 0, 0.0, 0
        for k in range(args.seg, n_tok + args.seg, args.seg):
            while j < len(marks) and marks[j][0] < k:
                j += 1
            if j >= len(marks):
                break
            ntk, tt = marks[j]
            if tt > start_t:
                segs.append({"from": start_tok, "to": ntk, "tok_per_s": round((ntk - start_tok) / (tt - start_t), 1)})
            start_tok, start_t = ntk, tt
        total_t = marks[-1][1] if marks else 0.0
        full = "".join(pieces)
        ids = tok.encode(full, add_special_tokens=False)
        for sg in segs:
            sg["repeat"] = repeat_rate(ids, min(sg["from"], len(ids)), min(sg["to"], len(ids)))
        os.makedirs(args.text_dir, exist_ok=True)
        text_path = os.path.join(args.text_dir, f"{args.tag}_p{i}.txt")
        with open(text_path, "w", encoding="utf-8") as tf:
            tf.write(full)
        rec = {"tag": args.tag, "problem": i, "tokens": n_tok, "seconds": round(total_t, 1),
               "tok_per_s": round(n_tok / total_t, 1) if total_t else None, "seg": args.seg, "segments": segs,
               "ttft_s": round(first_t - t0, 2) if first_t else None, "temperature": args.temperature,
               "hit_max_tokens": n_tok >= stats["budget"] - 50, "budget": stats["budget"], "text_file": text_path,
               "force_len": args.force_len, "forced": stats["forced"]}
        flag = "（写满上限）" if rec["hit_max_tokens"] else ""
        if args.force_len:
            flag += f"（强制继续思考 {stats['forced']} 次）"
        print(f"[{args.tag}] 第 {i + 1} 题：{n_tok} tokens{flag}，{total_t:.0f} 秒，平均 {rec['tok_per_s']} tok/s")
        for sg in segs:
            print(f"    {sg['from']:>6}-{sg['to']:<6} {sg['tok_per_s']:>6} tok/s   重复率 {sg['repeat']}")
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def report(args):
    agg = defaultdict(lambda: defaultdict(list))  # tag -> 段起点 -> [tok/s]
    rep = defaultdict(lambda: defaultdict(list))  # tag -> 段起点 -> [重复率]
    seg = None
    with open(args.out, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            seg = r["seg"]
            for s in r["segments"]:
                bucket = (s["from"] // r["seg"]) * r["seg"]
                agg[r["tag"]][bucket].append(s["tok_per_s"])
                if s.get("repeat") is not None:
                    rep[r["tag"]][bucket].append(s["repeat"])
    tags = sorted(agg)
    buckets = sorted({b for t in tags for b in agg[t]})
    print(f"{'位置(token)':>14} | " + " | ".join(f"{t:>28}" for t in tags))
    for b in buckets:
        cells = []
        for t in tags:
            v = agg[t].get(b)
            rp = rep[t].get(b)
            rtxt = f" 重复{sum(rp) / len(rp):.2f}" if rp else ""
            cells.append(f"{sum(v) / len(v):>6.1f} tok/s n={len(v)}{rtxt}" if v else "")
        print(f"{b:>6}-{b + seg:<7} | " + " | ".join(f"{c:>28}" for c in cells))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000/v1")
    ap.add_argument("--model", default="default")
    ap.add_argument("--tokenizer", default="/root/autodl-tmp/models/Qwen3-8B")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--n", type=int, default=4, help="测试题目数")
    ap.add_argument("--start", type=int, default=0, help="从第几道题开始（用于分批跑）")
    ap.add_argument("--problems", default=None, help="题目文件（.jsonl 或 .txt），不给则用内置的 6 道题")
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seg", type=int, default=2048, help="每段多少 token")
    ap.add_argument("--out", default="bench_long.jsonl")
    ap.add_argument("--text-dir", default="long_outputs", help="保存每道题完整输出的目录")
    ap.add_argument("--force-len", type=int, default=0,
                    help="预算强制：思考不到这么多 token 就补 Wait 让模型继续（0 = 关闭）")
    ap.add_argument("--ids", default="", help="只跑这些题号（从 0 开始，逗号分隔），优先于 --start/--n")
    ap.add_argument("--context-len", type=int, default=32768,
                    help="服务端的 --context-length；输出上限会自动缩到 上下文长度 - 题目长度")
    ap.add_argument("--max-forces", type=int, default=20, help="每道题最多强制几次")
    ap.add_argument("--wait-text", default="\n\nWait, ", help="强制继续时补上的文字")
    ap.add_argument("--report", action="store_true", help="只汇总已有结果")
    a = ap.parse_args()
    if a.report:
        report(a)
    else:
        assert a.tag, "请用 --tag 指定本次测试的名字"
        run(a)
