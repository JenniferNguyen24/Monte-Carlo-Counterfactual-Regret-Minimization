"""
Vanilla CFR with SIMULTANEOUS updates.
Đây sẽ là algo dùng cho theory validation, chứng minh regret decomposition lemma. 

Phần khác biệt nhất với cfr. 
Phần cfr trong file cfr.py thật ra sẽ update liên tục trong quá trình
traverse cây. Theo lý thuyết số lớn thì nó vẫn sẽ hội tụ, tuy nhiên thì 
theo các chứng minh trong report mình viết thì sigma^t phải được giữ cố định
trong suốt vòng lặp t mà không update mỗi lần chơi trong vòng lặp.
Thế nên file này sẽ
1. Snapshot strategy ngay lần đầu duyệt cây
2. Duyệt cây với một fixed strategy mà không đổi
3. Tích delta vào trong buffer
4. Commit buffer vào cuối vòng lặp
Điều này link rất nhiều đến quá trình online learning và offline learning trong
RL. 
Sử dụng offline learning giúp dễ dàng chứng minh chi tiết phần Regret Decomposition
Lemma. 

Một điều quan trọng nữa cần để ý, là trong regret mình sẽ ignore probability của
chính mình có đạt đến được information set đó hay không, để có thể
1. Train được hết toàn bộ các information set
2. Tính counterfactual regret đúng với định nghĩa, là regret của mình là bao nhiêu
kể từ information set này, chứ không phải regret của mình là bao nhiêu kể từ root.

Tuy nhiên, trong average strategy, mình nhất định phải nhân với reach probability của
chính mình, vì: 
Average strategy là để trả lời: "Tổng thể, ta chơi thế nào?" — nên phải cân theo mức độ 
thường xuyên đến đó. Info set hiếm đến thì đóng góp ít vào chiến lược trung bình.
Regret thì ngược lại: phải bỏ qua tần suất, để mọi info set đều được học tử tế.

"""
from __future__ import annotations
import numpy as np

from kuhn import (
    ACTIONS, DEALS, CHANCE_PROB,
    is_terminal, current_player, terminal_utility, infoset_key,
)
from cfr import Trainer, Node

N_ACTIONS = len(ACTIONS)


class SimultaneousCFR(Trainer):
    """Vanilla CFR where sigma^t is frozen for the whole of iteration t."""

    def iterate(self) -> None:
        # ---- 1. snapshot sigma^t (frozen for this entire iteration) ----
        snapshot = {k: n.strategy() for k, n in self.nodes.items()}

        # ---- 2. buffers for this iteration's updates ----
        regret_delta: dict[str, np.ndarray] = {}
        strategy_delta: dict[str, np.ndarray] = {}

        # ---- 3. traverse using ONLY the snapshot ----
        for cards in DEALS:
            for player in (0, 1):
                self._cfr(cards, "", player, 1.0, 1.0, CHANCE_PROB,
                          snapshot, regret_delta, strategy_delta)

        # ---- 4. commit ----
        for key, delta in regret_delta.items():
            self.node(key).cumulative_regret += delta
        for key, delta in strategy_delta.items():
            self.node(key).cumulative_strategy += delta

    def _sigma(self, key: str, snapshot: dict) -> np.ndarray:
        """Strategy from the FROZEN snapshot. New nodes start uniform."""
        if key in snapshot:
            return snapshot[key]
        self.node(key)                                   # register the node
        uniform = np.ones(N_ACTIONS) / N_ACTIONS
        snapshot[key] = uniform
        return uniform

    def _cfr(self, cards, history, player,
             reach_p0, reach_p1, reach_chance,
             snapshot, regret_delta, strategy_delta) -> float:

        if is_terminal(history):
            util_p1 = terminal_utility(history, cards)
            return util_p1 if player == 0 else -util_p1

        turn = current_player(history)
        key = infoset_key(cards[turn], history)
        sigma = self._sigma(key, snapshot)

        action_values = np.zeros(N_ACTIONS)
        node_value = 0.0

        for i, action in enumerate(ACTIONS):
            if turn == 0:
                action_values[i] = self._cfr(
                    cards, history + action, player,
                    reach_p0 * sigma[i], reach_p1, reach_chance,
                    snapshot, regret_delta, strategy_delta)
            else:
                action_values[i] = self._cfr(
                    cards, history + action, player,
                    reach_p0, reach_p1 * sigma[i], reach_chance,
                    snapshot, regret_delta, strategy_delta)
            node_value += sigma[i] * action_values[i]

        if turn == player:
            # pi_{-i}: everyone except the traversing player, chance included
            reach_others = (reach_p1 if player == 0 else reach_p0) * reach_chance
            reach_self = reach_p0 if player == 0 else reach_p1

            if key not in regret_delta:
                regret_delta[key] = np.zeros(N_ACTIONS)
                strategy_delta[key] = np.zeros(N_ACTIONS)

            # counterfactual regret: weighted by pi_{-i}, NOT pi_i
            regret_delta[key] += reach_others * (action_values - node_value)
            # average strategy: weighted by our own reach pi_i
            strategy_delta[key] += reach_self * sigma

        return node_value

    def current_profile(self) -> dict[str, np.ndarray]:
        return {k: n.strategy() for k, n in self.nodes.items()}

