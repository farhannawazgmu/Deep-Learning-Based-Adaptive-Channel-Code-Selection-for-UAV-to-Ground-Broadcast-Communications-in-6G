# make_figures.py

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

# ---------------------------------------------------------------------------
# Paths. Everything is found relative to this script, so it runs anywhere
# as long as the submission folder structure stays the same.
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent          # the "Figures for Report" folder
BASE = HERE.parent                              # the submission folder
CODES = BASE / "Codes"
DATA = BASE / "Dataset"
RES = DATA / "results"
OUT = HERE                                      # write the images next to this script

NOMETA = {"Software": None}

# shared style, so the figures look the same every time
plt.rcParams.update({"font.family": "DejaVu Serif", "axes.edgecolor": "#444",
    "axes.linewidth": 0.8, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.7, "axes.axisbelow": True, "font.size": 10,
    "xtick.color": "#333", "ytick.color": "#333"})

SHORT = ["Random", "Fixed", "Reactive", "CNN", "LSTM"]
C = ["#999999", "#B4531F", "#0B6E8F", "#2E8B57", "#123E5A"]
DARK = "#123E5A"; BLUE = "#0B6E8F"; GREEN = "#2E8B57"; ORANGE = "#B4531F"; INK = "#222"

def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

def save(fig, name):
    fig.savefig(OUT / name, dpi=500, bbox_inches="tight",
                facecolor="white", metadata=NOMETA)
    plt.close(fig)
    print("  wrote", name)

# ===========================================================================
# Figure 2. One example flight. (needs the channel simulator and the BER table)
# This figure is just an illustration of one flight, it is deterministic.
# ===========================================================================
def fig_channel():
    sys.path.insert(0, str(CODES))
    import channel
    import codes as CO
    rng = np.random.default_rng(3)
    nodes = channel.make_cluster(22, 140., rng)
    snr, K, uav = channel.cluster_channel(nodes, 35., 11., rng)
    t = np.arange(snr.shape[0]) * 0.2
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.7))
    clean(ax[0])
    ax[0].plot(t, snr.max(1), color="#2E8B57", lw=1.3, label="best sensor")
    ax[0].plot(t, np.median(snr, 1), color="#0B6E8F", lw=1.3, label="median sensor")
    ax[0].plot(t, snr.min(1), color="#B4531F", lw=1.3, label="worst sensor")
    ax[0].fill_between(t, snr.min(1), snr.max(1), color="#0B6E8F", alpha=0.07)
    ax[0].set_xlabel("time [s]"); ax[0].set_ylabel("SNR [dB]")
    ax[0].legend(fontsize=7, loc="upper right")
    ax[0].set_title("(a) Cluster SNR over one flight", fontsize=9.5)
    ber, cfg, berint = CO.load_ber(DATA / "ber_table.csv")
    order = CO.rate_order(cfg)
    yb = np.array([CO.label_coverage(snr[i], K[i], berint, cfg, order) for i in range(len(t))])
    rate = cfg.R.values[yb]
    clean(ax[1])
    ax[1].step(t, rate, where="mid", color="#123E5A", lw=1.3)
    ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("best broadcast rate R")
    ax[1].set_yticks([0.25, 0.33, 0.5, 0.67, 0.75])
    ax[1].set_title("(b) Best rate rises then falls", fontsize=9.5)
    fig.tight_layout(); save(fig, "fig_channel.png")

# ===========================================================================
# Figure 3. The two model architectures. (a drawing, no data needed)
# ===========================================================================
def fig_arch():
    def box(ax, x, y, w, h, text, ec, fc="white", fs=8.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
            boxstyle="round,pad=0.2,rounding_size=1.1", fc=fc, ec=ec, lw=1.4, zorder=3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, zorder=4)
    def arrow(ax, x1, y1, x2, y2, col="#666"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
            mutation_scale=10, color=col, lw=1.2, zorder=2))
    def grid_input(ax, x, y):
        nc, nr, cs = 10, 7, 0.8
        for i in range(nc):
            for j in range(nr):
                ax.add_patch(Rectangle((x + i * cs, y + j * cs), cs, cs,
                    fc="#EAF1F8", ec="#B9C4CE", lw=0.4, zorder=3))
        ax.add_patch(Rectangle((x, y), nc * cs, nr * cs, fill=False, ec=DARK, lw=1.1, zorder=4))
        ax.text(x + nc * cs / 2, y + nr * cs + 1.2, "input 10 x 7", ha="center", fontsize=8, color=DARK)
        ax.text(x + nc * cs / 2, y - 1.5, "10 slots", ha="center", fontsize=7, color="#666")
        ax.text(x - 1.0, y + nr * cs / 2, "7 feat.", ha="center", va="center", fontsize=7, color="#666", rotation=90)
        return x + nc * cs, y + nr * cs / 2
    def three_heads(ax, x, yc, col):
        hh = 3.0; gap = 0.9; w = 12
        ys = [yc + hh + gap, yc, yc - hh - gap]
        labels = ["rate $R$  softmax(5)", "block $N$  softmax(3)", "list $L$  softmax(4)"]
        for yy, lb in zip(ys, labels):
            box(ax, x, yy - hh / 2, w, hh, lb, col, fs=7.6)
        return ys, w
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.4))
    for ax in axes:
        ax.set_xlim(0, 86); ax.set_ylim(2, 26); ax.axis("off")
    yc = 14
    ax = axes[0]
    ax.text(43, 25, "(a) 1D-CNN (predictive)", ha="center", fontsize=10, fontweight="bold", color=DARK)
    rx, ry = grid_input(ax, 1, 10)
    box(ax, 13, 15.5, 13, 5.0, "Conv1D 24\nk3, causal, ReLU (x2)", GREEN, fs=7.4)
    box(ax, 13, 8.5, 13, 4.5, "global avg pool", GREEN, fs=7.8)
    box(ax, 31, 11.5, 11, 5, "Dense 32\nReLU", BLUE, fs=8)
    ys, hw = three_heads(ax, 47, yc, GREEN)
    box(ax, 65, 12.5, 11, 3.2, "code $(R,N,L)$", ORANGE, fc="#FBEEE6", fs=7.8)
    arrow(ax, rx, ry, 13, 18.0); arrow(ax, 19.5, 15.4, 19.5, 13.1)
    arrow(ax, 19.5, 8.4, 31, 13.0); arrow(ax, 42, 14, 47, 14)
    for yy in ys: arrow(ax, 42, 14, 47, yy)
    for yy in ys: arrow(ax, 59, yy, 65, 14.1)
    ax = axes[1]
    ax.text(43, 25, "(b) LSTM (predictive)", ha="center", fontsize=10, fontweight="bold", color=DARK)
    rx, ry = grid_input(ax, 1, 10)
    box(ax, 14, 11.5, 13, 5.2, "LSTM 24\n(reads slots in order)", GREEN, fs=7.6)
    box(ax, 32, 11.5, 10, 5, "Dense 32\nReLU", BLUE, fs=8)
    ys, hw = three_heads(ax, 47, yc, GREEN)
    box(ax, 65, 12.5, 11, 3.2, "code $(R,N,L)$", ORANGE, fc="#FBEEE6", fs=7.8)
    arrow(ax, rx, ry, 14, 14); arrow(ax, 27, 14, 32, 14)
    for yy in ys: arrow(ax, 42, 14, 47, yy)
    for yy in ys: arrow(ax, 59, yy, 65, 14.1)
    fig.tight_layout(); save(fig, "fig_arch.png")

# ===========================================================================
# Figure 4. Coverage objective bars.
# ===========================================================================
def fig_partA():
    dA = pd.read_csv(RES / "partA_full_results.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.9))
    b = ax[0].bar(SHORT, dA.meet90, color=C); clean(ax[0]); ax[0].set_ylim(0, 100)
    ax[0].set_ylabel("% slots reaching 90%")
    ax[0].set_title("(a) Coverage reliability (higher better)", fontsize=9.5)
    for r, v in zip(b, dA.meet90):
        ax[0].text(r.get_x() + r.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=8, fontweight="bold")
    b = ax[1].bar(SHORT, dA.energy / 1000, color=C); clean(ax[1])
    ax[1].set_ylabel("decoding energy (x1000)")
    ax[1].set_title("(b) Decoding energy (lower better)", fontsize=9.5)
    for r, v in zip(b, dA.energy):
        ax[1].text(r.get_x() + r.get_width() / 2, v / 1000 + 0.3, f"{v/1000:.1f}", ha="center", fontsize=8, fontweight="bold")
    for a in (ax[0], ax[1]):
        a.set_xticks(range(len(SHORT))); a.set_xticklabels(SHORT, rotation=18, fontsize=8)
    fig.tight_layout(); save(fig, "fig_partA.png")

# ===========================================================================
# Figure 5. Horizon study.
# ===========================================================================
def fig_horizon():
    dH = pd.read_csv(RES / "horizon_sweep.csv")
    fig, ax = plt.subplots(figsize=(4.0, 3.0)); clean(ax)
    tau = dH.H * 0.2
    ax.fill_between(tau, dH.reactive, dH.predictive, color="#DCEAD9", alpha=0.9, label="gain from looking ahead")
    ax.plot(tau, dH.predictive, "o-", color="#123E5A", lw=2, ms=5, label="Predictive (LSTM)")
    ax.plot(tau, dH.reactive, "s--", color="#0B6E8F", lw=1.8, ms=5, label="Reactive (MLP)")
    for x, r, p in zip(tau, dH.reactive, dH.predictive):
        ax.annotate(f"+{p-r:.0f}", (x, (r + p) / 2), ha="center", va="center", fontsize=7.5, color="#2E8B57", fontweight="bold")
    ax.set_xlabel("look-ahead delay $\\tau$ [s]"); ax.set_ylabel("% slots reaching 90%")
    ax.set_title("Looking ahead wins more as delay grows", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="lower left")
    fig.tight_layout(); save(fig, "fig_horizon.png")

# ===========================================================================
# Figure 6. Throughput and fairness bars.
# ===========================================================================
def fig_partB():
    dT = pd.read_csv(RES / "partB_throughput_results.csv")
    dF = pd.read_csv(RES / "partB_fairness_results.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.9))
    b = ax[0].bar(SHORT, dT.throughput, color=C); clean(ax[0]); ax[0].set_ylim(0, 0.72)
    ax[0].set_ylabel("delivered throughput  $R\\times$cov")
    ax[0].set_title("(a) Throughput objective (higher better)", fontsize=9.5)
    for r, v in zip(b, dT.throughput):
        ax[0].text(r.get_x() + r.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=8, fontweight="bold")
    b = ax[1].bar(SHORT, dF.all_served, color=C); clean(ax[1]); ax[1].set_ylim(0, 100)
    ax[1].set_ylabel("% slots serving every sensor")
    ax[1].set_title("(b) Fairness objective (higher better)", fontsize=9.5)
    for r, v in zip(b, dF.all_served):
        ax[1].text(r.get_x() + r.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=8, fontweight="bold")
    for a in (ax[0], ax[1]):
        a.set_xticks(range(len(SHORT))); a.set_xticklabels(SHORT, rotation=18, fontsize=8)
    fig.tight_layout(); save(fig, "fig_partB.png")

# ===========================================================================
# Figure 7. Speed sweep.
# ===========================================================================
def fig_speed():
    dS = pd.read_csv(RES / "speed_sweep.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.8))
    clean(ax[0])
    ax[0].plot(dS.speed, dS.predictive, "o-", color="#123E5A", lw=1.8, ms=5, label="Predictive (LSTM)")
    ax[0].plot(dS.speed, dS.reactive, "s--", color="#0B6E8F", lw=1.6, ms=5, label="Reactive (MLP)")
    ax[0].set_xlabel("drone speed [m/s]"); ax[0].set_ylabel("% slots reaching 90%")
    ax[0].set_title("(a) Both methods vs speed", fontsize=9.5); ax[0].legend(fontsize=7.5)
    clean(ax[1])
    ax[1].plot(dS.speed, dS.gain, "o-", color="#B4531F", lw=1.8, ms=5)
    ax[1].fill_between(dS.speed, 0, dS.gain, color="#F3E3D7")
    for x, g in zip(dS.speed, dS.gain):
        ax[1].text(x, g + 0.4, f"+{g:.0f}", ha="center", fontsize=7.5, color="#B4531F", fontweight="bold")
    ax[1].set_xlabel("drone speed [m/s]"); ax[1].set_ylabel("look-ahead gain [points]")
    ax[1].set_title("(b) Gain grows with speed", fontsize=9.5); ax[1].set_ylim(0, max(dS.gain) + 4)
    fig.tight_layout(); save(fig, "fig_speed.png")

# ===========================================================================
# Figure 8. Transition study.
# ===========================================================================
def fig_transition():
    dTr = pd.read_csv(RES / "transition_analysis.csv")
    fig, ax = plt.subplots(figsize=(4.0, 3.0)); clean(ax)
    x = np.arange(2); w = 0.36
    ax.bar(x - w / 2, dTr.reactive, w, color="#0B6E8F", label="Reactive (MLP)")
    ax.bar(x + w / 2, dTr.predictive, w, color="#123E5A", label="Predictive (LSTM)")
    for i in range(2):
        ax.annotate(f"+{dTr.gain[i]:.0f}", (x[i], max(dTr.reactive[i], dTr.predictive[i]) + 3),
                    ha="center", fontsize=9, color="#B4531F", fontweight="bold")
    lbl = [f"steady\n({dTr.share[0]:.0f}% of slots)", f"transition\n({dTr.share[1]:.0f}% of slots)"]
    ax.set_xticks(x); ax.set_xticklabels(lbl, fontsize=8.5)
    ax.set_ylabel("% slots reaching 90%"); ax.set_ylim(0, 105)
    ax.set_title("Advantage concentrates in transition slots", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="lower left")
    fig.tight_layout(); save(fig, "fig_transition.png")

# ===========================================================================
if __name__ == "__main__":
    print("Reading data from:", BASE)
    print("Writing figures into:", OUT)
    print()

    # the five result figures, drawn straight from your result CSVs
    print("Result figures:")
    fig_partA()
    fig_horizon()
    fig_partB()
    fig_speed()
    fig_transition()

    # the architecture drawing (no data needed)
    print("Architecture figure:")
    fig_arch()

    # the example flight (needs Codes and the BER table). if it is not
    # reachable the script still finishes the rest and just skips this one.
    print("Example flight figure:")
    try:
        fig_channel()
    except Exception as e:
        print("  skipped fig_channel.png (could not reach Codes or ber_table.csv):", e)

    print()
    print("Done. All images are 500 dpi PNG in:", OUT)
