"""
Là 3 algos sẽ được dùng để plot sự hội tụ. 
Counterfactual Regret Minimization — vanilla CFR and two Monte-Carlo variants.

The three algorithms differ ONLY in which parts of the game tree they visit:

    1. Vanilla CFR        : traverse the ENTIRE tree every iteration (exact, slow)- no bias, no variance
    2. External sampling  : sample chance + opponent actions, traverse all of our actions 
                            (unbiased, small variance, cheaper)
    3. Outcome sampling   : sample a single trajectory (cheapest, highest variance)

All three share the same update rule at an information set: regret matching.
The update rule of the strategy s at an information set I for these three are the same: 

                                    Regret matching

The key object to remember is we use counterfactual distribution to derive the regret:

    v(I) = sum{all h in I}  pi_{-i}(h) * u_i(h)

Notice how pi_i is not included? Because we boldly exclude our own reach probability
from the counterfactual value. 
We only care about others' reach probability, because we want to know how much we regret not taking an action.
We do not care about our own reach probability, because we are not interested in how much we regret taking an action
that we did take. And also, because changing actions at information set I is not 
going to change our own reach probability to I', and its regret, we can completely ignore
our own reach probabiliy. 
Remember: Using original expected probability will get the regret values coupling to each other,
and we do not want that. We want to derive the regret values indepenedently after observing it. 
"""

from __future__ import annotations
import random
import numpy as np


# Import the game environment
# I call this game environment because my background is reinforcement learning
# We call this a game environment that responses with rewards to the players' actions. 
from kuhn import (
    ACTIONS, DEALS, CHANCE_PROB, PASS, BET,
    is_terminal, current_player, terminal_utility, infoset_key,
)

N_ACTIONS = len(ACTIONS)


class Node:
    """
    On each information set holds 
    1. Cumulative average regret
    2. cumulative strategy.
    
    """

    __slots__ = ("key", "cumulative_regret", "cumulative_strategy")

    def __init__(self, key: str):
        self.key = key
        self.cumulative_regret = np.zeros(N_ACTIONS)
        self.cumulative_strategy = np.zeros(N_ACTIONS)

    def strategy(self) -> np.ndarray:
        """
        Regret matching: play each action with probability proportional to its
        POSITIVE cumulative regret. Those with highest cumulative regret will get 
        the highest adjustment. 
        Actions we do not regret get no weight.
        If nothing has positive regret yet, play uniformly.
        """
        positive = np.maximum(self.cumulative_regret, 0.0)
        total = positive.sum()
        if total > 0:
            return positive / total
        return np.ones(N_ACTIONS) / N_ACTIONS

    def average_strategy(self) -> np.ndarray:
        """
        One key that I insist repeatedly, the current strategy might oscillate forever,
        but the average strategy is what makes it converge. 
        (Look at rock-paper-scissors), we can have a really extreme current strategy,
        but the average strategy can converge to the Nash of (1/3, 1/3, 1/3)
        
        """
        total = self.cumulative_strategy.sum()
        if total > 0:
            return self.cumulative_strategy / total
        return np.ones(N_ACTIONS) / N_ACTIONS


class Trainer:
    """
    Base class holding the information-set table.
    This is implemented with help from Claude for the structure of the code. 
    The baseline evaluation is validated by me. 
    Remember the formula: 
    R_full <= sum_I R^{T, +}_imm(I) <= |I| * sqrt(A(I) * T)
    Then we know that the average per-iteration regret: 
    R_T/T converges to 0. 
    """

    def __init__(self, seed: int | None = None):
        self.nodes: dict[str, Node] = {}
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

    def node(self, key: str) -> Node:
        if key not in self.nodes:
            self.nodes[key] = Node(key)
        return self.nodes[key]

    def average_strategy_profile(self) -> dict[str, np.ndarray]:
        return {k: n.average_strategy() for k, n in self.nodes.items()}

    def max_positive_regret(self) -> float:
        """max_I max_a R^T,+(I, a) — the quantity the Blackwell bound constrains."""
        if not self.nodes:
            return 0.0
        return max(
            float(np.maximum(n.cumulative_regret, 0.0).max())
            for n in self.nodes.values()
        )

    def sum_positive_immediate_regret(self) -> float:
        """
        sum_I R^T,+_imm(I) — the RIGHT-HAND SIDE of the Regret Decomposition
        Lemma, i.e. the bound on the player's overall regret.
        """
        return sum(
            float(np.maximum(n.cumulative_regret, 0.0).max())
            for n in self.nodes.values()
        )


# ---------------------------------------------------------------------------
# 1. Vanilla CFR — full tree traversal, exact counterfactual values
# ---------------------------------------------------------------------------

class VanillaCFR(Trainer):
    """
    Walks the entire game tree each iteration, enumerating all 6 deals.
    Exact but expensive. Serves as the ground-truth baseline.
    """

    def iterate(self) -> None:
        for cards in DEALS:
            for player in (0, 1):
                self._cfr(cards, "", player, 1.0, 1.0, CHANCE_PROB)

    def _cfr(
        self,
        cards: tuple[int, int],
        history: str,
        player: int,
        reach_p0: float,
        reach_p1: float,
        reach_chance: float,
    ) -> float:
        if is_terminal(history):
            util_p1 = terminal_utility(history, cards)
            return util_p1 if player == 0 else -util_p1

        turn = current_player(history)
        key = infoset_key(cards[turn], history)
        node = self.node(key)
        sigma = node.strategy()

        action_values = np.zeros(N_ACTIONS)
        node_value = 0.0

        for i, action in enumerate(ACTIONS):
            if turn == 0:
                action_values[i] = self._cfr(
                    cards, history + action, player,
                    reach_p0 * sigma[i], reach_p1, reach_chance,
                )
            else:
                action_values[i] = self._cfr(
                    cards, history + action, player,
                    reach_p0, reach_p1 * sigma[i], reach_chance,
                )
            node_value += sigma[i] * action_values[i]

        if turn == player:
            # pi_{-i}: everyone EXCEPT the traversing player (incl. chance)
            reach_others = (reach_p1 if player == 0 else reach_p0) * reach_chance
            reach_self = reach_p0 if player == 0 else reach_p1

            # counterfactual regret: weighted by pi_{-i}, NOT by pi_i
            node.cumulative_regret += reach_others * (action_values - node_value)

            # average strategy is weighted by our OWN reach pi_i
            node.cumulative_strategy += reach_self * sigma

        return node_value


# ---------------------------------------------------------------------------
# 2. External Sampling MCCFR
# ---------------------------------------------------------------------------

class ExternalSamplingMCCFR(Trainer):
    """
    Sample chance outcomes and the OPPONENT's actions; enumerate all of the
    traversing player's own actions.

    Đây là phần Monte Carlo đảm nhận, dù có traverse cả cây hay không,
    nó vẫn giữ nguyên distribution và công thức tính regret, vẫn là unbiased estimator,
    tuy nhiên variance sẽ cao hơn rất nhiều. 
    """

    def iterate(self) -> None:
        for player in (0, 1):
            cards = self.rng.choice(DEALS)
            self._traverse(cards, "", player)

    def _traverse(self, cards: tuple[int, int], history: str, player: int) -> float:

        # Nếu đã ở nút terminate, return utility cho player 1, nếu player 0 thì return -utility
        if is_terminal(history):
            util_p1 = terminal_utility(history, cards)
            return util_p1 if player == 0 else -util_p1

        turn = current_player(history)
        key = infoset_key(cards[turn], history)
        node = self.node(key)
        sigma = node.strategy()

        # Nếu là người đang chơi
        if turn == player:
            # enumerate ALL our actions
            action_values = np.zeros(N_ACTIONS)
            for i, action in enumerate(ACTIONS):
                action_values[i] = self._traverse(cards, history + action, player)
            node_value = float(sigma @ action_values)

            # counterfactual regret: trọng số by pi_{-i}, NOT by pi_i
            node.cumulative_regret += action_values - node_value
            return node_value

        # Nếu là đối thủ, ta sample a single action từ strategy sigma mà đối thủ đang chơi
        i = int(self.np_rng.choice(N_ACTIONS, p=sigma))
        node.cumulative_strategy += sigma
        return self._traverse(cards, history + ACTIONS[i], player)


# ---------------------------------------------------------------------------
# 3. Outcome Sampling MCCFR
# ---------------------------------------------------------------------------

class OutcomeSamplingMCCFR(Trainer):
    """
    Phần này sẽ không được cập nhật trong report hoặc sẽ được cập nhật sau, 
    do phần code importance sampling khá khó hiểu, và tôi cũng chưa hiểu rõ lắm.

    Sample a SINGLE trajectory to a terminal node. Cheapest per iteration, but
    requires explicit importance weighting (1/q) to stay unbiased, which
    inflates variance considerably.

    Epsilon-greedy exploration keeps the sampling probability q bounded away
    from zero — the regret bound scales like 1/sqrt(delta) with delta the
    minimum sampling probability, so an unexplored branch would blow it up.
    """

    def __init__(self, seed: int | None = None, epsilon: float = 0.6):
        super().__init__(seed)
        self.epsilon = epsilon

    def iterate(self) -> None:
        for player in (0, 1):
            cards = self.rng.choice(DEALS)
            self._traverse(cards, "", player, 1.0, 1.0, 1.0)

    def _traverse(
        self,
        cards: tuple[int, int],
        history: str,
        player: int,
        reach_self: float,
        reach_others: float,
        sample_prob: float,
    ) -> float:
        if is_terminal(history):
            util_p1 = terminal_utility(history, cards)
            util = util_p1 if player == 0 else -util_p1
            return util / sample_prob          # importance correction

        turn = current_player(history)
        key = infoset_key(cards[turn], history)
        node = self.node(key)
        sigma = node.strategy()

        if turn == player:
            # epsilon-greedy sampling policy keeps every action reachable
            sample_policy = self.epsilon / N_ACTIONS + (1 - self.epsilon) * sigma
        else:
            sample_policy = sigma

        i = int(self.np_rng.choice(N_ACTIONS, p=sample_policy))
        q = sample_policy[i]

        if turn == player:
            util = self._traverse(
                cards, history + ACTIONS[i], player,
                reach_self * sigma[i], reach_others, sample_prob * q,
            )
            # counterfactual regret for the sampled action, extended to all
            # actions via the standard outcome-sampling estimator
            w = util * reach_others
            regret = np.zeros(N_ACTIONS)
            regret[i] = w * (1.0 - sigma[i]) * q / q
            for j in range(N_ACTIONS):
                if j != i:
                    regret[j] = -w * sigma[i]
            node.cumulative_regret += regret
            return util * sigma[i]

        util = self._traverse(
            cards, history + ACTIONS[i], player,
            reach_self, reach_others * sigma[i], sample_prob * q,
        )
        node.cumulative_strategy += reach_others * sigma / sample_prob
        return util
