"""
从 SGLang 服务日志里按位置统计接受长度和速度。
SGLang 每隔一段解码步会打印一行 Decode batch，其中：
  #token     = 当前所有运行中请求的 token 总数（并发为 1 时就是这条请求的上下文长度）
  accept len = 这段时间内的平均接受长度（不开投机解码时没有这一项，按 1 计）
只有在 #running-req 为 1 时，#token 才等于单条请求的位置，所以脚本只统计这些行。

用法：
    python parse_accept_log.py sglang_eagle.log --seg 4096
    # 对比投机组和不开投机的基线组，按位置拆分加速比：
    python parse_accept_log.py sglang_tengyunw_aime30.log --base sglang_nospec_long.log --seg 4096

拆分公式（每一段）：
    加速比 = 投机速度 / 基线速度 = 接受长度 τ × 效率 η
    η = 基线每步耗时 / 投机每轮耗时，其中 投机每轮耗时 = τ / 投机速度
"""
import argparse
import re
from collections import defaultdict

PAT = re.compile(r"#running-req:\s*(\d+),\s*#token:\s*(\d+)")
ACC = re.compile(r"accept len:\s*([\d.]+)")
TPS = re.compile(r"gen throughput \(token/s\):\s*([\d.]+)")


def load(path, seg):
    acc, thr = defaultdict(list), defaultdict(list)
    n = 0
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "Decode batch" not in line:
                continue
            m, t = PAT.search(line), TPS.search(line)
            if not m or not t or int(m[1]) != 1:
                continue
            a = ACC.search(line)
            tps = float(t[1])
            if tps <= 0:
                continue
            b = (int(m[2]) // seg) * seg
            acc[b].append(float(a[1]) if a else 1.0)
            thr[b].append(tps)
            n += 1
    return acc, thr, n


def mean(x):
    return sum(x) / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--seg", type=int, default=2048)
    ap.add_argument("--base", default="", help="不开投机解码的服务日志，用来按位置拆分加速比")
    a = ap.parse_args()

    acc, thr, n = load(a.log, a.seg)
    if not n:
        print("没有找到并发为 1 的 Decode batch 日志行。请确认日志是用 tee 保存的服务日志。")
        return
    print(f"共解析 {n} 行日志（并发为 1 的部分）\n")

    if not a.base:
        print(f"{'位置(token)':>15} | {'平均接受长度':>8} | {'平均速度(tok/s)':>10} | {'每轮耗时(ms)':>8} | {'样本数':>5}")
        for b in sorted(acc):
            al, tp = mean(acc[b]), mean(thr[b])
            print(f"{b:>6}-{b + a.seg:<8} | {al:>12.2f} | {tp:>15.1f} | {1000 * al / tp:>12.1f} | {len(acc[b]):>6}")
        return

    _, bthr, bn = load(a.base, a.seg)
    print(f"基线日志共 {bn} 行\n")
    print(f"{'位置(token)':>15} | {'接受长度τ':>7} | {'投机tok/s':>8} | {'基线tok/s':>8} | "
          f"{'投机每轮ms':>8} | {'基线每步ms':>8} | {'效率η':>6} | {'加速比':>6} | 样本(投机/基线)")
    for b in sorted(acc):
        if b not in bthr:
            continue
        tau, sp, bs = mean(acc[b]), mean(thr[b]), mean(bthr[b])
        t_round, t_base = 1000 * tau / sp, 1000 / bs
        print(f"{b:>6}-{b + a.seg:<8} | {tau:>10.2f} | {sp:>10.1f} | {bs:>10.1f} | {t_round:>11.1f} | "
              f"{t_base:>11.1f} | {t_base / t_round:>8.3f} | {sp / bs:>7.2f}x | {len(acc[b])}/{len(bthr[b])}")


if __name__ == "__main__":
    main()
