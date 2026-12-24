#!/usr/bin/env python3
"""V5+warm1+今日优化 B/C/D 三组 vs FP16 B组 vs V5 50局合并对照报告。
B=+KV_A补同步交叠; C=+P2-2视觉零拷贝; D=两项组合 (均含P2-4视觉塔)"""
import glob, json
import numpy as np

GV5 = "/userdata/pi05-deploy/results/nightly_v5_7step"
GFP16B = "/userdata/pi05-deploy/results/nightly_v5warm_b_7step"
GROUPS = {
    "OPT-B (+KV_A交叠)": "/userdata/pi05-deploy/results/nightly_v5opt_b_7step",
    "OPT-C (+视觉零拷贝)": "/userdata/pi05-deploy/results/nightly_v5opt_c_7step",
    "OPT-D (两项组合)": "/userdata/pi05-deploy/results/nightly_v5opt_d_7step",
}
OUT = "/userdata/pi05-deploy/results/nightly_v5opt_bcd_report.md"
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
    data = [("V5(7步)", load(GV5)), ("FP16 B组(warm1)", load(GFP16B))]
    for k, v in GROUPS.items():
        data.append((k, load(v)))
    L = ["# V5+warm1 今日优化 B/C/D 三组 vs FP16 B组 vs V5 对照报告(各 50 局@520 步)", "",
         "| 组 | 成功率 | 推理P50 | P95max | 平均步数 | 总墙钟 |", "|---|---|---|---|---|---|"]
    for name, g in data:
        s = stat(g)
        L.append(f"| {name} | {s['succ']}/{s['n']} = {s['succ']/s['n']*100:.0f}% | {s['p50']:.0f}ms | {s['p95']:.0f}ms | {s['steps']:.0f} | {s['wall']:.1f}h |" if s
                 else f"| {name} | (未完成/无数据) | — | — | — | — |")
    L += ["", "## 逐任务对照", "", "| 任务 | " + " | ".join(n for n, _ in data) + " |", "|---|" + "---|" * len(data)]
    for t in range(10):
        cells = []
        for _, g in data:
            x = stat(g, t)
            cells.append(f"{x['succ']}/{x['n']} @ {x['p50']:.0f}ms" if x else "—")
        L.append(f"| {t} {NAMES[t]} | " + " | ".join(cells) + " |")
    bb = load(GFP16B)
    for k, _ in GROUPS.items():
        g = load(GROUPS[k])
        L += ["", f"## 逐局翻转({k} vs FP16 B组)", "", "| 任务 | 种子 | FP16 B组 | 本组 |", "|---|---|---|---|"]
        flips = 0
        for (t, s) in sorted(bb):
            x, y = bb[(t, s)], g.get((t, s))
            if y and x["success"] != y["success"]:
                flips += 1
                L.append(f"| {t} | {s} | {'✅' if x['success'] else '❌'}{x['steps']}步 | {'✅' if y['success'] else '❌'}{y['steps']}步 |")
        if not flips:
            L.append("| — | — | 无翻转 | — |")
    L.append("")
    open(OUT, "w").write("\n".join(L))
    print("\n".join(L))
    print("已存:", OUT)


if __name__ == "__main__":
    main()
