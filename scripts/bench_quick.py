"""
快速测速：对正在运行的 SGLang 服务逐条发送数学题，统计每秒生成的 token 数。
用法：
    python bench_quick.py --tag baseline          # 不开投机解码时
    python bench_quick.py --tag eagle3            # 开启 EAGLE-3 时
    python bench_quick.py --tag eagle3 --max-tokens 8192 --temperature 0.6
结果会追加写入 bench_results.jsonl，方便之后对比。
"""
import argparse
import json
import time

from openai import OpenAI

PROBLEMS = [
    "Find all real x such that x^2 - 5x + 6 = 0. Show your reasoning.",
    "A train travels 120 km in 1.5 hours, then 80 km in 1 hour. What is its average speed for the whole trip?",
    "How many positive divisors does 360 have?",
    "Compute the sum of the first 50 positive odd integers.",
    "If log_2(x) + log_2(x - 2) = 3, find x.",
    "A bag has 3 red and 5 blue balls. Two are drawn without replacement. What is the probability both are red?",
    "Find the remainder when 7^100 is divided by 13.",
    "The sides of a triangle are 13, 14 and 15. Find its area.",
    "How many ways can 6 people sit around a round table?",
    "Solve for integer n: n^2 + n - 132 = 0, n > 0.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000/v1")
    ap.add_argument("--model", default="default")
    ap.add_argument("--tag", required=True, help="本次测试的名字，如 baseline / eagle3")
    ap.add_argument("--n", type=int, default=10, help="测试题目数（最多 10）")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out", default="bench_results.jsonl")
    args = ap.parse_args()

    client = OpenAI(base_url=args.url, api_key="none")

    # 预热一次，避免把 CUDA Graph 等初始化时间算进去
    client.chat.completions.create(model=args.model, messages=[{"role": "user", "content": "1+1=?"}], max_tokens=32)

    total_tokens, total_time, rows = 0, 0.0, []
    for i, q in enumerate(PROBLEMS[: args.n]):
        t0 = time.perf_counter()
        r = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "user", "content": q}],
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        dt = time.perf_counter() - t0
        ntok = r.usage.completion_tokens
        total_tokens += ntok
        total_time += dt
        rows.append({"i": i, "tokens": ntok, "seconds": round(dt, 2), "tok_per_s": round(ntok / dt, 1)})
        print(f"[{args.tag}] 第 {i + 1} 题：{ntok} tokens，{dt:.1f} 秒，{ntok / dt:.1f} tok/s")

    summary = {
        "tag": args.tag,
        "n": len(rows),
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "total_tokens": total_tokens,
        "total_seconds": round(total_time, 1),
        "tok_per_s": round(total_tokens / total_time, 1),
        "per_problem": rows,
    }
    print(f"\n[{args.tag}] 合计 {total_tokens} tokens，{total_time:.1f} 秒，平均 {summary['tok_per_s']} tok/s")
    with open(args.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
