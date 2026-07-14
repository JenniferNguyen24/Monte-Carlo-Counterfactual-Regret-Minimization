# Monte Carlo Counterfactual Regret Minimization

CFR and MCCFR built from scratch for imperfect-information games, benchmarked on
**Kuhn Poker**, with the regret bounds that link per-iteration regret to global
equilibrium convergence **verified numerically** rather than cited.

![Convergence to Nash and validation of the regret bounds](convergence.png)

Every claim in this README is a number you can read off that figure or reproduce
by running the code.

---

## Headline results — 20,000 iterations

| Algorithm | Exploitability | Game value (P1) | Error vs −1/18 | log-log slope | Time |
|---|---:|---:|---:|---:|---:|
| **Vanilla CFR** | **0.0026** | −0.055557 | `1e-6` | −0.482 | 7.0 s |
| **External Sampling MCCFR** | 0.0074 | −0.055642 | `9e-5` | −0.592 | **2.2 s** |
| **Outcome Sampling MCCFR** | 0.0136 | −0.055663 | `1e-4` | −0.490 | 2.4 s |

Exact Nash value of Kuhn Poker: **−1/18 = −0.055556**. All three recover it.

An exploitability of 0.0026 means the average strategy is a **0.0026-Nash
equilibrium**: a perfect adversary, given the strategy in full, extracts only
0.0026 chips per hand from it.

### Exploitability vs iterations — the decay is the point

| T | Vanilla CFR | External Sampling | Outcome Sampling |
|---:|---:|---:|---:|
| 10 | 0.1698 | 0.5000 | 0.5792 |
| 100 | 0.0404 | 0.1843 | 0.4213 |
| 1,000 | 0.0114 | 0.0412 | 0.1872 |
| 10,000 | 0.0037 | 0.0095 | 0.0469 |
| 20,000 | **0.0026** | 0.0074 | 0.0136 |

**Panel (a)** plots exactly this. A `1/√T` rate means
`log(T^−1/2) = −0.5 · log T`, so on log-log axes it is a **straight line of slope
−0.5**. Measured: **−0.48, −0.59, −0.49** against a theoretical −0.50. That
straight line *is* the empirical confirmation of `O(1/√T)` — not an
illustration of it.

---

## Why Kuhn Poker

The smallest game that still has everything that matters — private information, a
genuine bluffing equilibrium — **and a known analytical Nash equilibrium**.

That last point is what separates a *validation* from a *demo*. Without a known
solution you can only report "the algorithm converged to something." With one you
can report "the algorithm converged to the **right** thing."

Its Nash equilibrium is a one-parameter family, `α ∈ [0, 1/3]`:

```
P1, card J    : bet with prob  α          ← bluffs the WORST card
P1, card Q    : never bet                 ← the middle card is the worst to bet
P1, card K    : bet with prob  3α         ← value-bets the best card
P2, card J|p  : bet with prob  1/3
P2, card Q|b  : call with prob 1/3
```

**12 information sets, 2 actions each. Payoff range Δ = 4.**

### The learned strategy is a genuine member of that family

This is **panel (c)**, and it is the strongest single piece of evidence in the
project:

| infoset | learned | theory | check |
|---|---:|---:|---|
| `J` — bluff the worst card | **0.2460** | = α | CFR *chose* α = 0.246 |
| `K` — value-bet the best card | **0.7358** | = 3α = **0.738** | ✓ to 3 decimals |
| `Qpb` | **0.5911** | = α + 1/3 = **0.579** | ✓ |
| `Jp`, `Qb` | 0.3406, 0.3551 | = 1/3 | ✓ |
| `Q` — never bet the middle card | 0.0026 | = 0 | ✓ |
| `Kb`, `Kp`, `Kpb` | 0.9999, 0.9998, 1.0000 | = 1 | ✓ |

Nobody told the algorithm that `K = 3α`. It picked α = 0.246 on its own, and the
`K` frequency landed on 0.7358 against a predicted 0.738. Hitting a *structural
relationship* it was never given is far stronger evidence than merely watching a
loss curve go down.

**And it learned to bluff.** Betting the worst card (J) with positive probability
is not a heuristic anyone coded — it falls out of regret minimization, because a
player who only ever bets `K` is trivially readable and never gets paid.

---

## What is implemented

| Algorithm | Tree coverage per iteration | Estimator |
|---|---|---|
| **Vanilla CFR** | entire tree, all 6 deals | exact counterfactual values |
| **External Sampling MCCFR** | sample chance + opponent, enumerate own actions | unbiased, **no importance weight needed** |
| **Outcome Sampling MCCFR** | a single trajectory | unbiased via `1/q` importance weighting |
| **Simultaneous CFR** | entire tree, strategy snapshotted | exact, with a well-defined `σᵗ` |

Plus an **exact** best-response routine — brute-forces all `2⁶ = 64` pure
strategies per player — so exploitability carries *no* approximation error.

**Why External Sampling needs no importance weight.** It samples chance and the
opponent with probability exactly `π₋ᵢ`, which is precisely the weight in the
counterfactual value `v(I) = Σ_h π₋ᵢ(h)·u(h)`. A weighted sum *is* the
expectation under those weights, so sampling that way is unbiased for free.
Outcome Sampling deliberately samples off-distribution (ε-greedy, to keep every
branch reachable) and must therefore divide by `q` to correct the bias.

---

## The chain being validated

```
regret matching at each infoset
        │  Blackwell approachability
        ▼
R_imm(I)  ≤  Δ·√(|A|·T)                          [LOCAL bound]
        │  ★ Regret Decomposition Lemma
        ▼
R_full    ≤  Σ_I R⁺_imm(I)  ≤  Δ·|ℐ|·√(|A|·T)    [GLOBAL bound]
        │  ÷ T
        ▼
average regret  =  O(1/√T)  →  0                 [NO-REGRET]
        │  folk theorem (zero-sum)
        ▼
expl(σ̄)  ≤  (R₁+R₂)/T  →  0   ⟹   σ̄ → Nash      [CONVERGENCE]
```

### The ★ step is the load-bearing one

`R_full` compares your strategy against **any** fixed strategy in the game — a
space of size `2^|ℐ|`. For Kuhn that is `2⁶ = 64`. For real poker it is
`2^(10¹⁴)`, more strategies than there are atoms in the universe. You cannot take
that max.

The lemma says you never have to: **minimize regret independently and locally at
each information set, then sum.** `|ℐ|` tiny maxima over 2–3 actions each,
instead of one impossible maximum over `2^|ℐ|` strategies.

Without this lemma, CFR is an idea that cannot be run.

### Why counterfactual value, and not ordinary expected value

The counterfactual value weights by `π₋ᵢ` — the probability *everyone else*
reaches `h` — and deliberately **excludes** our own reach `πᵢ`.

That exclusion is the whole trick. Take a toy tree `I₁ →(prob p) I₂ →(prob q)
payoff 10`:

| | regret at `I₂` | contains `p`? |
|---|---|---|
| counterfactual (weight `π₋ᵢ`) | `10(1−q)` | **no** → `I₂` is decoupled from `I₁` |
| expected value (weight `πᵢ·π₋ᵢ`) | `10·p·(1−q)` | **yes** → `I₂` is coupled to `I₁` |

Coupling is fatal. Suppose `p = 0.01` (we rarely reach `I₂`) and we are playing
`I₂` badly. The naive regret is `10 × 0.01 = 0.1` — negligible — so `I₂` never
learns. Then `I₁` notices the branch looks promising and raises `p`… into a
subtree that is still played badly. It loses, lowers `p`, and `I₂` goes back to
having no incentive to learn. **The loop never converges.**

The counterfactual regret is `10(1−q) = 10` regardless of how small `p` is. `I₂`
learns *now*, so that when it later *becomes* frequently visited, it is already
good. That is what "counterfactual" means: *assume* you get here, and play it
well anyway.

Note the asymmetry in the code — it is deliberate:

```python
node.cumulative_regret   += reach_others * (action_values - node_value)   # π₋ᵢ
node.cumulative_strategy += reach_self   * sigma                          # πᵢ
```

Regret is deliberately *distorted* (drop `πᵢ`) so the optimisation decouples. The
**average strategy is not** (keep `πᵢ`), so the strategy you finally return is
the true, undistorted one.

---

## Direct numerical verification (`theory_validation.py`)

Most CFR repositories plot "exploitability goes down" and stop. This module
checks **every individual link** — including the Decomposition Lemma itself,
which almost nobody verifies because in a real game its left-hand side is
uncomputable.

Kuhn Poker is small enough to compute `R_full` **exactly**, using the linearity
of utility in the opponent's strategy:

```
Σ_t u₁(s′, σ₂ᵗ)  =  T · u₁(s′, σ̄₂)                          [linearity]

  ⟹  R_full₁  =  T · BR₁(σ̄₂)   −   Σ_t u₁(σ₁ᵗ, σ₂ᵗ)
                 └──────────┘       └──────────────┘
                 exact best          realized value,
                 response            accumulated during
                 (64 pure strats)    training
```

Both terms are exact. No approximation anywhere.

### Results

| # | Check | Result |
|---|---|---|
| **0** | Linearity of utility — *the assumption everything above rests on* | error **`7.1e-15`** (machine precision) |
| **1** | Regret Decomposition: `R_full ≤ Σ_I R⁺_imm(I)` | **holds at every checkpoint** |
| **2** | Folk theorem: `expl ≤ (R₁+R₂)/T` | both sides **exactly equal** |
| **3** | Blackwell: `R⁺_imm(I) ≤ Δ√(\|A\|T)` | holds, **50× slack** |
| **4** | Rate `O(1/√T)` | log-log slope **−0.540** (theory −0.500) |
| **5** | Convergence | game value **−0.055506** vs −1/18 = −0.055556 |

Check **0** is not ceremonial — if linearity failed, the exact `R_full`
computation in checks 1–2 would be measuring nothing. It is verified first for
that reason.

Check **1** measures how *loose* the bound is, too: `Σ_I R⁺_imm(I) / R_full`
comes out between **1.00× and 1.13×** on Kuhn. The bound is tight here because
the game tree is shallow. It gets much looser as depth grows, since it sums
regret from branches a single consistent strategy could never all reach.

### A real bug this caught

The first version of this validation **failed** — the Decomposition Lemma was
violated for player 2 (`R_full = 16.11` against a bound of `12.40`). The lemma is
a *theorem*. So the code was wrong.

The cause: `cfr.py` updates `cumulative_regret` **during** the tree traversal. By
the time the traversal reaches the second deal, the regrets from the first have
already shifted the strategy. **`σᵗ` is a moving target within a single
iteration** — it is not a fixed strategy at all.

For *convergence* that is harmless, and it is what most CFR code does. But every
theorem in the chain is stated for a **fixed `σᵗ` held constant across iteration
`t`**. The exact `R_full` computation was faithfully measuring a quantity that
did not exist.

`src/cfr_simultaneous.py` fixes it: snapshot the strategy at the start of the
iteration, traverse using only the snapshot, buffer the regret deltas, commit at
the end. With a well-defined `σᵗ`, the lemma holds at every checkpoint — as it
must.

**This is the part of the project worth talking about in an interview.** Not that
CFR was implemented, but that the theory was checked tightly enough to expose a
silent mismatch between the code and the theorem it was supposed to satisfy — and
that the distinction between "harmless for convergence" and "fatal for
verification" was understood.

---

## A second honest finding: the lemma under sampling

The check above uses **exact** regrets (Vanilla / Simultaneous CFR). What happens
if you run the same check against the **sampled** regrets that MCCFR accumulates?

| Algorithm | Regrets are | Chained bound `expl ≤ Σ_I R⁺_imm(I)/T` |
|---|---|---|
| Vanilla CFR | **exact** | holds at every checkpoint |
| External Sampling MCCFR | **estimated** | violated at 13/38 checkpoints |
| Outcome Sampling MCCFR | **estimated** | violated at 9/38 checkpoints |

**This is not a bug either.** The lemma bounds the *true* regret. MCCFR only
holds an *unbiased estimate* of it, and the Lanctot et al. (2009) bound is a
**high-probability** statement —

```
R^T  ≤  (Δ + M/√p) · |ℐ|·√(|A|·T) / √δ        with probability 1 − p
```

— not a pathwise one. Individual sample paths dipping below the bound is exactly
what that `1 − p` is there to permit. Vanilla CFR, which computes the regrets
exactly, satisfies it pathwise at every single checkpoint, as it must.

The `1/√δ` factor (with `δ` the minimum sampling probability) is also why Outcome
Sampling uses ε-greedy exploration: let any branch's sampling probability go to
zero and the bound explodes. With `ε = 0.6` over 2 actions, `δ ≥ 0.3`, so
`1/√δ ≤ 1.83` and the bound stays meaningful.

---

## Running it

```bash
pip install -r requirements.txt

python experiments.py         # convergence, all three algorithms
python theory_validation.py   # verify every link in the chain
python make_figure.py         # regenerate convergence.png
```

```
mccfr-kuhn/
├── src/
│   ├── kuhn.py                # game rules + analytical Nash (validation only)
│   ├── cfr.py                 # regret matching, Vanilla CFR, ES-MCCFR, OS-MCCFR
│   ├── cfr_simultaneous.py    # CFR with a well-defined σᵗ (needed for validation)
│   └── best_response.py       # exact best response → exploitability
├── experiments.py             # convergence + algorithm comparison
├── theory_validation.py       # numerical verification of the theory chain
├── make_figure.py             # generates convergence.png
└── requirements.txt
```

Dependencies: `numpy`, `matplotlib`. Nothing else.

---

## Limitations worth stating

- **Nash convergence is guaranteed only for two-player zero-sum games.** The folk
  theorem step relies on the average realized value `ū` cancelling between the
  two players — which requires `u₂ = −u₁`. In general-sum or multi-player
  settings CFR still converges to a *coarse correlated equilibrium*, but **not**
  necessarily Nash.

- **The bound is loose in any real game.** `Δ·|ℐ|·√(|A|·T)` carries a factor of
  `|ℐ|`. On Kuhn (`|ℐ| = 12`) the Blackwell bound has 50× slack. For real poker
  (`|ℐ| ~ 10¹⁴`) it is *true but practically useless* — CFR converges vastly
  faster than it promises. The gap between the theory and the practice here is
  real, and pretending otherwise would be dishonest.

- **Kuhn Poker is a toy.** 12 information sets. The value of the project is the
  *methodology* — exact validation against a known solution — not the scale.
  Scaling to real poker needs abstraction, and abstraction brings its own
  approximation error that none of the above bounds account for.

---

## References

- Zinkevich, Johanson, Bowling, Piccione (2007). *Regret Minimization in Games
  with Incomplete Information.* — the Regret Decomposition Lemma
- Lanctot, Waugh, Zinkevich, Bowling (2009). *Monte Carlo Sampling for Regret
  Minimization in Extensive Games.* — MCCFR and its sampling bounds
- Blackwell (1956). *An analog of the minimax theorem for vector payoffs.* —
  approachability, the basis of regret matching
- Kuhn (1950). *A Simplified Two-Person Poker.* — the game itself
