"""用 E1-E6 的实测 CSV 出报告插图。

与 make_figures.py（早期示意版本）不同，本脚本只读 lab/results 下的真实数据，
缺哪组就跳过并在控制台提示，不生成占位图。

用法：
    python lab/bench/figures_report.py
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for _name in ["Microsoft YaHei", "SimHei", "DengXian"]:
    try:
        font_manager.findfont(_name, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_name]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 9

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), "results")
OUT = os.path.join(os.path.dirname(HERE), "figures")
os.makedirs(OUT, exist_ok=True)

C_PP = "#2f5597"
C_TG = "#c55a11"
C_GRAY = "#808080"


def load(name):
    path = os.path.join(RESULTS, name)
    if not os.path.isfile(path):
        print("[skip] 缺少 %s" % name)
        return []
    with open(path, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("status") == "ok"]


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def fig_e1_threads():
    rows = load("e1_threads.csv")
    if not rows:
        return
    rows.sort(key=lambda r: int(r["threads"]))
    x = [int(r["threads"]) for r in rows]
    pp = [num(r["pp_ts"]) for r in rows]
    tg = [num(r["tg_ts"]) for r in rows]

    fig, ax1 = plt.subplots(figsize=(6.0, 3.3), dpi=300)
    ax1.plot(x, pp, "o-", color=C_PP, lw=1.6, ms=4.5, label="预填充 pp384")
    ax1.set_xlabel("线程数")
    ax1.set_ylabel("预填充吞吐 / (token/s)", color=C_PP)
    ax1.tick_params(axis="y", labelcolor=C_PP)
    ax1.set_xticks(x)
    ax1.grid(axis="y", ls=":", lw=0.6, color="#d9d9d9")

    ax2 = ax1.twinx()
    ax2.plot(x, tg, "s--", color=C_TG, lw=1.6, ms=4.2, label="解码 tg128")
    ax2.set_ylabel("解码吞吐 / (token/s)", color=C_TG)
    ax2.tick_params(axis="y", labelcolor=C_TG)

    ax1.axvline(6, ls=":", lw=1.0, color=C_GRAY, label="_nolegend_")
    ax1.text(6.15, 0.12, "6 个性能核", fontsize=8, color="#606060",
             transform=ax1.get_xaxis_transform())

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8, frameon=False)
    ax1.set_title("Qwen3-0.6B Q4_K_M 线程扩展性（512 上下文）", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_e1_threads.png"))
    plt.close(fig)
    print("fig_e1_threads.png")


def fig_e2_quant():
    rows = [r for r in load("e2_quant.csv") if r.get("gpu_layers") in ("0", "")]
    if not rows:
        return
    labels = ["%s %s" % (r["params"], r["quant"]) for r in rows]
    tg = [num(r["tg_ts"]) for r in rows]
    pp = [num(r["pp_ts"]) for r in rows]

    fig, ax = plt.subplots(figsize=(6.0, 3.3), dpi=300)
    xi = range(len(rows))
    w = 0.38
    b1 = ax.bar([i - w / 2 for i in xi], pp, width=w, color=C_PP, label="预填充 pp384")
    b2 = ax.bar([i + w / 2 for i in xi], tg, width=w, color=C_TG, label="解码 tg128")
    ax.set_xticks(list(xi))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("吞吐 / (token/s)")
    ax.grid(axis="y", ls=":", lw=0.6, color="#d9d9d9")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("量化档位与模型规模（6 线程，512 上下文）", fontsize=9.5)
    for bars in (b1, b2):
        for b in bars:
            ax.annotate("%.0f" % b.get_height(), (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_e2_quant.png"))
    plt.close(fig)
    print("fig_e2_quant.png")


def fig_e6_depth():
    rows = load("e6_depth.csv")
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6.0, 3.3), dpi=300)
    for kv, style, color in (("f16", "-o", C_TG), ("q8_0", "--s", C_PP)):
        pts = sorted([r for r in rows if r.get("kv") == kv], key=lambda r: int(r["depth"]))
        if not pts:
            continue
        x = [int(r["depth"]) for r in pts]
        y = [num(r["tg_ts"]) for r in pts]
        ax.plot(x, y, style, color=color, lw=1.6, ms=4.2,
                label="KV %s" % ("FP16" if kv == "f16" else "Q8_0"))
    ax.set_xscale("log", base=2)
    ax.set_xlabel("KV 深度 / token")
    ax.set_ylabel("解码吞吐 / (token/s)")
    ax.grid(ls=":", lw=0.6, color="#d9d9d9")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("解码吞吐随 KV 深度衰减（0.6B Q4_K_M，6 线程）", fontsize=9.5)
    ax.set_xticks([512, 2048, 4096, 8192])
    ax.set_xticklabels(["512", "2048", "4096", "8192"])
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_e6_depth.png"))
    plt.close(fig)
    print("fig_e6_depth.png")


def fig_e3_backend():
    rows = load("e3_backend.csv")
    if not rows:
        return
    rows.sort(key=lambda r: int(r["gpu_layers"]))
    labels = ["CPU" if r["gpu_layers"] == "0" else "%s 层卸载" % r["gpu_layers"] for r in rows]
    pp = [num(r["pp_ts"]) for r in rows]
    tg = [num(r["tg_ts"]) for r in rows]

    fig, ax = plt.subplots(figsize=(6.0, 3.3), dpi=300)
    xi = range(len(rows))
    w = 0.38
    ax.bar([i - w / 2 for i in xi], pp, width=w, color=C_PP, label="预填充 pp384")
    ax.bar([i + w / 2 for i in xi], tg, width=w, color=C_TG, label="解码 tg128")
    ax.set_yscale("log")
    ax.set_xticks(list(xi))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("吞吐 / (token/s，对数轴)")
    ax.grid(axis="y", ls=":", lw=0.6, color="#d9d9d9")
    ax.legend(fontsize=8, frameon=False)
    for i, (a, b) in enumerate(zip(pp, tg)):
        ax.annotate("%.0f" % a, (i - w / 2, a), ha="center", va="bottom", fontsize=7)
        ax.annotate("%.0f" % b, (i + w / 2, b), ha="center", va="bottom", fontsize=7)
    ax.set_title("GPU 卸载档位对比（0.6B Q4_K_M，RTX 4070 Laptop）", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_e3_backend.png"))
    plt.close(fig)
    print("fig_e3_backend.png")


def fig_e4_context():
    rows = [r for r in load("e4_context.csv")]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6.0, 3.3), dpi=300)
    for kv, style, color in (("f16", "-o", C_PP), ("q8_0", "--s", C_TG)):
        pts = sorted([r for r in rows if r.get("kv") == kv], key=lambda r: int(r["ctx"]))
        if not pts:
            continue
        x = [int(r["ctx"]) for r in pts]
        y = [num(r["pp_ts"]) for r in pts]
        ax.plot(x, y, style, color=color, lw=1.6, ms=4.2,
                label="KV %s" % ("FP16" if kv == "f16" else "Q8_0"))
    ax.set_xscale("log", base=2)
    ax.set_xticks([512, 2048, 4096, 8192])
    ax.set_xticklabels(["512", "2048", "4096", "8192"])
    ax.set_xlabel("提示长度 / token")
    ax.set_ylabel("预填充吞吐 / (token/s)")
    ax.grid(ls=":", lw=0.6, color="#d9d9d9")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("预填充吞吐随上下文长度衰减", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_e4_context.png"))
    plt.close(fig)
    print("fig_e4_context.png")


if __name__ == "__main__":
    fig_e1_threads()
    fig_e2_quant()
    fig_e3_backend()
    fig_e4_context()
    fig_e6_depth()
