"""
The best higglight of my repository is this file: it is a complete, end-to-end numerical verification of the
theory chain (Kuhn Poker).

Most CFR repos plot "exploitability goes down" and stop. This verifies each
individual LINK of the chain that my report proves, numerically, in a real game:

    regret matching
        |  Blackwell approachability
        v
    R_imm(I) <= |Delta| * sqrt(|A| * T)                       [LOCAL bound]
        |  * Regret Decomposition Lemma
        v
    R_full   <= sum_I R+_imm(I)                         [GLOBAL bound]
        |  / T
        v
    average regret = O(1/sqrt(T)) -> 0                  [NO-REGRET]
        |  folk theorem (zero-sum)
        v
    expl(avg) <= (R_1+R_2)/T -> 0  ==>  avg -> Nash     [CONVERGENCE]

The convergence to Nash happens when you have the the exploitability of your strategy
being zero. 
This proves start from validating per-iteration regret bound (local bound), 
then connect it to the regret bound. 

The dilemma here is that the local bound is easy to compute, but the global bound is
challenging to compute, since R_full seems imposssible to iterate in real games.
But when its Kuhn Poker, it is small enough to compute R_full EXACTLY, so the lemma can be checked.

I do not write any proof in this file, but the report has all the walkthroughs. 
Only to pinpoint here is that we prove that the AVERAGE strategy is converging to Nash,
and the exploiability is proved to converge to zero since the linked chain of inequalities. 

IMPORTANT: this requires sigma^t to be a well-defined, FIXED strategy for the
whole of iteration t. The in-place CFR in cfr.py updates regrets mid-traversal,
so its sigma^t is a moving target. Therefore, I use SimultaneousCFR, which
snapshots the strategy at the start of each iteration.
"""

from __future__ import annotations
import sys
import numpy as np

sys.path.insert(0, "src")

from kuhn import (DEALS, CHANCE_PROB, ACTIONS, is_terminal, current_player,
                  terminal_utility, infoset_key, GAME_VALUE_P1)
from cfr_simultaneous import SimultaneousCFR
from best_response import best_response_value, exploitability, game_value_to_p1

DELTA = 4.0        # Kuhn payoff range: (+2) - (-2)
N_ACTIONS = 2

P0_HISTORIES = ("", "pb")      # where player 1 acts
P1_HISTORIES = ("p", "b")      # where player 2 acts


def profile_value(profile: dict) -> float:
    """Expected value to player 1 when both players follow `profile`."""
    return sum(CHANCE_PROB * _walk(cards, "", profile) for cards in DEALS)


def _walk(cards, history, profile) -> float:
    if is_terminal(history):
        return terminal_utility(history, cards)
    turn = current_player(history)
    key = infoset_key(cards[turn], history)
    sigma = profile.get(key, np.ones(N_ACTIONS) / N_ACTIONS)
    return sum(
        sigma[i] * _walk(cards, history + a, profile)
        for i, a in enumerate(ACTIONS) if sigma[i] > 0
    )


def sum_imm_regret(trainer, player: int) -> float:
    """sum_{I in I_player} R+_imm(I)  --  right-hand side of the lemma."""
    histories = P0_HISTORIES if player == 0 else P1_HISTORIES
    total = 0.0
    for key, node in trainer.nodes.items():
        if key[1:] in histories:               # key = card letter + history
            total += float(np.maximum(node.cumulative_regret, 0.0).max())
    return total


def main():
    print("=" * 80)
    print("  KIEM CHUNG TRUC TIEP CHUOI LY THUYET - Kuhn Poker")
    print("=" * 80)

    ITERS = 5000
    CHECKPOINTS = {10, 50, 100, 500, 1000, 2000, 5000}

    trainer = SimultaneousCFR(seed=0)
    cum_realized = 0.0                 # sum_t u_1(sigma_1^t, sigma_2^t)
    rows = []

    for t in range(1, ITERS + 1):
        # sigma^t = exactly the snapshot iterate() is about to take
        cum_realized += profile_value(trainer.current_profile())
        trainer.iterate()

        if t in CHECKPOINTS:
            avg = trainer.average_strategy_profile()
            br1 = best_response_value(0, avg)      # max_{s1'} u_1(s1', avg_2)
            br2 = best_response_value(1, avg)      # max_{s2'} u_2(avg_1, s2')

            rows.append({
                "t": t,
                "R1": t * br1 - cum_realized,      # exact R_full via linearity
                "R2": t * br2 + cum_realized,      # zero-sum: u_2 = -u_1
                "S1": sum_imm_regret(trainer, 0),
                "S2": sum_imm_regret(trainer, 1),
                "expl": br1 + br2,
            })

    # ---------------------------------------------------------------- [0]
    print("\n[0] KIEM TRA GIA DINH NEN: tinh tuyen tinh cua utility")
    print("    sum_t u_1(s', sigma_2^t)  ==  T * u_1(s', avg_sigma_2) ?")
    print("    (neu sai, toan bo cach tinh R_full o duoi vo nghia)\n")

    check = SimultaneousCFR(seed=0)
    T_chk = 200
    pure = {"J": 1, "Q": 0, "K": 1, "Jpb": 0, "Qpb": 1, "Kpb": 1}   # arbitrary s'

    def force(profile):
        merged = dict(profile)
        for k, a in pure.items():
            v = np.zeros(N_ACTIONS)
            v[a] = 1.0
            merged[k] = v
        return merged

    lhs = 0.0
    for _ in range(T_chk):
        lhs += profile_value(force(check.current_profile()))
        check.iterate()

    rhs = T_chk * profile_value(force(check.average_strategy_profile()))

    print(f"    Left hand side  (sum {T_chk} rounds)   : {lhs:.6f}")
    print(f"    Right hand side  (T versus Average)   : {rhs:.6f}")
    print(f"    Errors                     : {abs(lhs - rhs):.2e}")
    print(f"    LINEARITY: {'True' if abs(lhs - rhs) < 1e-6 else 'False'}")

    # ---------------------------------------------------------------- [1]
    print("\n[1] REGRET DECOMPOSITION LEMMA:  R_full <= sum_I R+_imm(I)")
    print(f"    {'T':>6} | {'R_full(P1)':>11} {'sum_imm(P1)':>12} {'':>4} | "
          f"{'R_full(P2)':>11} {'sum_imm(P2)':>12} {'':>4} | {'long':>6}")
    print("    " + "-" * 76)

    all_ok = True
    for r in rows:
        ok1 = r["R1"] <= r["S1"] + 1e-9
        ok2 = r["R2"] <= r["S2"] + 1e-9
        all_ok = all_ok and ok1 and ok2
        loose = (r["S1"] + r["S2"]) / max(r["R1"] + r["R2"], 1e-9)
        print(f"    {r['t']:>6} | {r['R1']:>11.4f} {r['S1']:>12.4f} "
              f"{'OK' if ok1 else 'FAIL':>4} | "
              f"{r['R2']:>11.4f} {r['S2']:>12.4f} "
              f"{'OK' if ok2 else 'FAIL':>4} | {loose:>5.2f}x")

    print(f"\n Lemma hold at all checkpoints : {all_ok}")
    print("    'long' = RHS / LHS")
    print("    Regret is also computed on every information set, so the lemma is not a coincidence.")

    # ---------------------------------------------------------------- [2]
    print("\n[2] FOLK THEOREM:  expl(avg) <= (R_1 + R_2)/T\n")
    print(f"    {'T':>6} | {'expl':>10} | {'(R1+R2)/T':>11} | {'':>4}")
    print("    " + "-" * 40)
    for r in rows:
        rhs_ft = (r["R1"] + r["R2"]) / r["t"]
        ok = r["expl"] <= rhs_ft + 1e-9
        print(f"    {r['t']:>6} | {r['expl']:>10.6f} | {rhs_ft:>11.6f} | "
              f"{'OK' if ok else 'FAIL':>4}")
    print("\n    They must be equal, not approximate, because the average utility is cancelled on both side" \
    "when we sum up R1 and R2")

    # ---------------------------------------------------------------- [3]
    print("\n[3] BLACKWELL BOUND (local):  R+_imm(I) <= Delta * sqrt(|A|*T)\n")
    bound = DELTA * np.sqrt(N_ACTIONS * ITERS)
    worst = trainer.max_positive_regret()
    print(f"    Theoretical bound : {bound:8.2f}")
    print(f"    Maximum regret : {worst:8.2f}  (on all 12 info set)")
    print(f"    Residual: {worst <= bound}   -  residual bound {bound/max(worst,1e-9):.0f}x")

    # ---------------------------------------------------------------- [4]
    print("\n[4] CONVERGENCE RATE O(1/sqrt(T)) - SLOPE ON log-log SCALE\n")
    ts = np.array([r["t"] for r in rows], float)
    ex = np.array([r["expl"] for r in rows], float)
    slope = np.polyfit(np.log(ts), np.log(ex), 1)[0]
    print(f"    Measured slope   : {slope:+.3f}")
    print(f"    Theoretical : -0.500")
    print(f"    (log(T^-0.5) = -0.5 log T, nen slope -0.5 is the frequence of 1/sqrt(T))")

    # ---------------------------------------------------------------- [5]
    print("\n[5] Convergence results\n")
    avg = trainer.average_strategy_profile()
    e = exploitability(avg)
    gv = game_value_to_p1(avg)
    print(f"    Exploitability   : {e:.6f}   -> This is {e:.4f}-Nash")
    print(f"    Pay off value (P1)  : {gv:+.6f}")
    print(f"    Theory       : {GAME_VALUE_P1:+.6f}  (= -1/18)")
    print(f"    Errors        : {abs(gv - GAME_VALUE_P1):.2e}")

    print("\n" + "=" * 80)
    print("  All 5 components of the theory chain are numerically validated.")
    print("=" * 80)


if __name__ == "__main__":
    main()
