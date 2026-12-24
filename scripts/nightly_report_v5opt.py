#!/usr/bin/env python3
"""V5+warm1+优化组合(D: P2-4视觉塔+P2-2视觉零拷贝+P2-7 KV_A交叠) vs FP16 B组 vs V5 50局对照报告。"""
import glob, json
import numpy as np

GV5 = "/userdata/pi05-deploy/results/nightly_v5_7step"
GB = "/userdata/pi05-deploy/results/nightly_v5warm_b_7step"
GO = "/userdata/pi05-deploy/results/nightly_v5opt_7step"
OUT = "/userdata/pi05-deploy/results/nightly_v5opt_report.md"
NAMES = {0: "汤+酱进篮", 1: "奶酪盒+黄油", 2: "开炉放壶", 3: "黑碗进抽屉", 4: "双杯分盘",
         5: "书进收纳盒", 6: "白杯+布丁", 7: "汤+奶酪盒", 8: "摩卡壶上炉", 9: "杯子进微波炉"}


def load(base):
    seen = {}
    for f in glob.glob(f"{base}/eval_dyn_report.json") + glob.glob(f"{base}/retry520/eval_dyn_report.json"):
        try:
            for r in json.load(open(f))["results"]:
                seen[(r["task"], r["seed"])] = r
        except Exception:
            pass
    return seen


def stat(g, t=None):
    rs = [r for (tt, _), r in g.items() if t is None or tt == t]
    if not rs:
        return None
    return {"n": len(rs), "succ": sum(r["success"] for r in rs),
            "p50": float(np.mean([r["act_p50_ms"] for r in rs])),
            "p95": float(max(r["act_p95_ms"] for r in rs)),
            "steps": float(np.mean([r["steps"] for r in rs])),
            "wall": float(np.sum([r["wall_s"] for r in rs]) / 3600)}


def main():
    a, b, o = load(GV5), load(GB), load(GO)
    groups = [("V5(7步)", a), ("B组 FP16(warm1步)", b), ("OPT组(warm1步+优化D)", o)]
    L = ["# V5+warm1+优化组合(D) vs FP16 B组 vs V5 对照报告(50局@520步)", "",
         "| 组 | 成功率 | 推理P50 | P95max | 平均步数 | 总墙钟 |", "|---|---|---|---|---|---|"]
    for name, g in groups:
        s = stat(g)
        L.append(f"| {name} | {s['succ']}/{s['n']} = {s['succ']/s['n']*100:.0f}% | {s['p50']:.0f}ms | {s['p95']:.0f}ms | {s['steps']:.0f} | {s['wall']:.1f}h |" if s else f"| {name} | (无数据) | — | — | — | — |")
    L += ["", "## 逐任务对照", "", "| 任务 | V5(7步) | B组 FP16(warm1步) | OPT组(warm1步) |", "|---|---|---|---|"]
    for t in range(10):
        cells = []
        for _, g in groups:
            x = stat(g, t)
            cells.append(f"{x['succ']}/{x['n']} @ {x['p50']:.0f}ms" if x else "—")
        L.append(f"| {t} {NAMES[t]} | " + " | ".join(cells) + " |")
    L += ["", "## 逐局翻转(OPT组 vs FP16 B组)", "", "| 任务 | 种子 | B组 FP16 | OPT组 |", "|---|---|---|---|"]
    flips = 0
    for (t, s) in sorted(b):
        x, y = b[(t, s)], o.get((t, s))
        if y and x["success"] != y["success"]:
            flips += 1
            L.append(f"| {t} | {s} | {'✅' if x['success'] else '❌'}{x['steps']}步 | {'✅' if y['success'] else '❌'}{y['steps']}步 |")
    if not flips:
        L.append("| — | — | 无翻转 | — |")
    L += ["", "## 逐局翻转(OPT组 vs V5)", "", "| 任务 | 种子 | V5 | OPT组 |", "|---|---|---|---|"]
    f2 = 0
    for (t, s) in sorted(a):
        x, y = a[(t, s)], o.get((t, s))
        if y and x["success"] != y["success"]:
            f2 += 1
            L.append(f"| {t} | {s} | {'✅' if x['success'] else '❌'}{x['steps']}步 | {'✅' if y['success'] else '❌'}{y['steps']}步 |")
    if not f2:
        L.append("| — | — | 无翻转 | — |")
    L.append("")
    open(OUT, "w").write("\n".join(L))
    print("\n".join(L))
    print("已存:", OUT)


if __name__ == "__main__":
    main()
