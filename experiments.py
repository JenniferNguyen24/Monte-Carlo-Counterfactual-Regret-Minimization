"""
Experiments: convergence to Nash + empirical validation of the regret bounds.

Three things are measured, corresponding exactly to the three links in the
theoretical chain:

    1. per-iteration regret    -> should decay as O(1/sqrt(T))       [Blackwell]
    2. Regret Decomposition    -> sum_I R_imm(I) should UPPER-BOUND
                                  the player's actual overall regret  [Lemma]
    3. exploitability          -> should decay as O(1/sqrt(T)) to 0   [Folk thm]

The log-log slope of each curve is measured and compared against the theoretical
-0.5. That is the actual empirical validation: a slope of -0.5 IS the signature
of a 1/sqrt(T) rate.
"""

from __future__ import annotations
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "src")

from kuhn import analytical_nash, GAME_VALUE_P1, all_infosets, ACTIONS
from cfr import VanillaCFR, ExternalSamplingMCCFR, OutcomeSamplingMCCFR
from best_response import exploitability, game_value_to_p1

# Blackwell constants for Kuhn Poker
DELTA = 4.0          # payoff range: +2 - (-2)
N_ACTIONS = 2
N_INFOSETS = 12


def log_checkpoints(max_t: int, n: int = 40) -> list[int]:
    """Logarithmically spaced checkpoints — we need log-log slopes."""
    pts = np.unique(np.round(np.logspace(0, np.log10(max_t), n)).astype(int))
    return [int(t) for t in pts if t >= 1]


def run(trainer, iterations: int, label: str) -> dict:
    checkpoints = set(log_checkpoints(iterations))
    history = {"t": [], "expl": [], "avg_regret": [], "sum_imm_regret": [], "bound": []}

    start = time.time()
    for t in range(1, iterations + 1):
        trainer.iterate()

        if t in checkpoints:
            profile = trainer.average_strategy_profile()
            expl = exploitability(profile)

            max_reg = trainer.max_positive_regret()
            sum_imm = trainer.sum_positive_immediate_regret()

            # Blackwell bound on average immediate regret at a single infoset:
            #   R_imm(I)/T  <=  Delta * sqrt(|A| * T) / T
            bound = DELTA * np.sqrt(N_ACTIONS * t) / t

            history["t"].append(t)
            history["expl"].append(max(expl, 1e-12))
            history["avg_regret"].append(max(max_reg / t, 1e-12))
            history["sum_imm_regret"].append(max(sum_imm / t, 1e-12))
            history["bound"].append(bound)

    elapsed = time.time() - start
    profile = trainer.average_strategy_profile()

    print(f"\n  {label}")
    print(f"    thời gian          : {elapsed:.1f}s ({iterations:,} vòng)")
    print(f"    exploitability     : {history['expl'][-1]:.6f}")
    print(f"    game value (P1)    : {game_value_to_p1(profile):+.6f}   "
          f"(lý thuyết {GAME_VALUE_P1:+.6f})")

    for key in ("expl", "avg_regret"):
        t = np.array(history["t"], dtype=float)
        y = np.array(history[key], dtype=float)
        mask = (t >= 50) & (y > 1e-10)
        if mask.sum() > 3:
            slope = np.polyfit(np.log(t[mask]), np.log(y[mask]), 1)[0]
            history[f"slope_{key}"] = slope
            print(f"    log-log slope ({key:10s}): {slope:+.3f}   (lý thuyết -0.500)")

    history["profile"] = profile
    history["label"] = label
    return history


def compare_to_nash(profile: dict) -> None:
    """Print the learned strategy alongside the analytical family."""
    print("\n" + "=" * 74)
    print("  Strategy học được vs Nash giải tích (P(bet) tại mỗi information set)")
    print("=" * 74)
    print(f"  {'infoset':<10}{'học được':>12}{'Nash a=0':>12}{'Nash a=1/6':>13}{'Nash a=1/3':>13}")
    print("  " + "-" * 60)

    nash_0 = analytical_nash(0.0)
    nash_16 = analytical_nash(1 / 6)
    nash_13 = analytical_nash(1 / 3)

    for key in all_infosets():
        learned = profile[key][1] if key in profile else float("nan")
        print(f"  {key:<10}{learned:>12.4f}{nash_0[key][1]:>12.4f}"
              f"{nash_16[key][1]:>13.4f}{nash_13[key][1]:>13.4f}")

    print("\n  Ghi chú: Nash của Kuhn Poker là một HỌ nghiệm (tham số alpha in [0,1/3]).")
    print("  CFR hội tụ về MỘT nghiệm trong họ đó — không nhất thiết trùng alpha nào.")
    print("  Thước đo đúng là exploitability -> 0, không phải khớp từng con số.")


def plot(runs: list[dict], path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), facecolor="#0d1117")
    fig.subplots_adjust(wspace=0.28, top=0.84, bottom=0.16)

    txt, grid = "#e6edf3", "#30363d"
    colors = {"Vanilla CFR": "#58a6ff",
              "External Sampling MCCFR": "#3fb950",
              "Outcome Sampling MCCFR": "#f0883e"}

    def style(ax, title, ylabel):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors=txt, labelsize=8)
        for s in ax.spines.values():
            s.set_color(grid)
        ax.set_title(title, color=txt, fontsize=10, fontweight="bold", loc="left")
        ax.set_xlabel("iterations T", color=txt, fontsize=9)
        ax.set_ylabel(ylabel, color=txt, fontsize=9)
        ax.grid(True, color=grid, alpha=0.3, lw=0.5, which="both")
        ax.set_xscale("log")
        ax.set_yscale("log")

    # (a) exploitability
    ax = axes[0]
    style(ax, "Exploitability → 0  (hội tụ về Nash)", "exploitability")
    for r in runs:
        ax.plot(r["t"], r["expl"], color=colors[r["label"]], lw=1.5,
                label=f"{r['label']}  (slope {r.get('slope_expl', float('nan')):+.2f})")
    t = np.array(runs[0]["t"], dtype=float)
    ax.plot(t, 1.0 / np.sqrt(t), color="#f85149", ls="--", lw=1.1,
            label="tham chiếu $1/\\sqrt{T}$")
    ax.legend(facecolor="#21262d", edgecolor=grid, labelcolor=txt, fontsize=7.5)

    # (b) average regret vs Blackwell bound
    ax = axes[1]
    style(ax, "Average regret vs Blackwell bound", "average regret")
    for r in runs:
        ax.plot(r["t"], r["avg_regret"], color=colors[r["label"]], lw=1.5,
                label=r["label"])
    ax.plot(runs[0]["t"], runs[0]["bound"], color="#f85149", ls="--", lw=1.3,
            label="bound $\\Delta\\sqrt{|A|T}/T$")
    ax.legend(facecolor="#21262d", edgecolor=grid, labelcolor=txt, fontsize=7.5)

    # (c) Regret Decomposition check
    ax = axes[2]
    style(ax, "Regret Decomposition: $\\sum_I R^+_{imm}(I)$ chặn trên overall regret",
          "average regret")
    r = runs[1]  # external sampling
    ax.plot(r["t"], r["sum_imm_regret"], color="#bc8cff", lw=1.6,
            label="$\\sum_I R^+_{imm}(I)/T$  (vế phải bổ đề)")
    ax.plot(r["t"], r["expl"], color="#3fb950", lw=1.6,
            label="exploitability  (đại lượng bị chặn)")
    ax.legend(facecolor="#21262d", edgecolor=grid, labelcolor=txt, fontsize=7.5)

    fig.suptitle("MCCFR trên Kuhn Poker — hội tụ Nash và kiểm chứng regret bound",
                 color=txt, fontsize=13, fontweight="bold", y=0.97)
    fig.savefig(path, dpi=145, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"\n  Đã lưu hình: {path}")


def main():
    ITERS = 20_000

    print("=" * 74)
    print("  MCCFR trên Kuhn Poker")
    print("=" * 74)
    print(f"  {N_INFOSETS} information set, {N_ACTIONS} action mỗi cái, payoff range Δ = {DELTA:.0f}")
    print(f"  Nash game value (P1) = {GAME_VALUE_P1:.6f} = -1/18")

    runs = [
        run(VanillaCFR(seed=0), ITERS, "Vanilla CFR"),
        run(ExternalSamplingMCCFR(seed=0), ITERS, "External Sampling MCCFR"),
        run(OutcomeSamplingMCCFR(seed=0), ITERS, "Outcome Sampling MCCFR"),
    ]

    compare_to_nash(runs[1]["profile"])
    plot(runs, "convergence.png")

    # ---------------------------------------------------------------------
    # Regret Decomposition Lemma
    #
    # The lemma bounds a player's TRUE overall regret by the TRUE sum of
    # immediate counterfactual regrets. Chained with the folk theorem:
    #
    #     expl  <=  (R_1 + R_2)/T  <=  sum_{all I} R+_imm(I) / T
    #
    # Vanilla CFR computes exact counterfactual regrets, so the chain must hold
    # pathwise at EVERY checkpoint. MCCFR only holds an unbiased *estimate* of
    # those regrets, and the Lanctot et al. (2009) bound is a HIGH-PROBABILITY
    # bound, not a pathwise one — so individual checkpoints can dip below.
    # Reporting that distinction honestly is the point of this section.
    # ---------------------------------------------------------------------
    print("\n" + "=" * 74)
    print("  Kiểm chứng Regret Decomposition Lemma")
    print("=" * 74)
    print("     expl  <=  (R_1 + R_2)/T  <=  sum_I R+_imm(I)/T\n")

    for r in runs:
        viol = sum(1 for s, e in zip(r["sum_imm_regret"], r["expl"]) if s < e - 1e-9)
        total = len(r["expl"])
        exact = "regret CHÍNH XÁC" if r["label"] == "Vanilla CFR" else "regret ƯỚC LƯỢNG"
        status = "GIỮ ở mọi checkpoint" if viol == 0 else f"vi phạm {viol}/{total} checkpoint"
        print(f"    {r['label']:<26} ({exact:16s}) : {status}")

    print("\n  Diễn giải:")
    print("    - Vanilla CFR dùng counterfactual regret CHÍNH XÁC -> bổ đề giữ")
    print("      trên từng đường chạy, đúng như lý thuyết.")
    print("    - MCCFR chỉ có ƯỚC LƯỢNG unbiased của regret đó. Bound của")
    print("      Lanctot (2009) là bound XÁC SUẤT CAO, không phải pathwise,")
    print("      nên từng checkpoint riêng lẻ có thể tụt xuống dưới. Đây là")
    print("      hành vi ĐÚNG như lý thuyết dự đoán, không phải lỗi.")


if __name__ == "__main__":
    main()

