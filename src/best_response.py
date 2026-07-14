"""
Exact best response and exploitability.

Exploitability is the direct answer to "how far from Nash are we?":

    expl(sigma_bar) = max_{s1'} u1(s1', sigma_bar_2)  +  max_{s2'} u2(sigma_bar_1, s2')

At a Nash equilibrium of a zero-sum game this is exactly 0, because neither
player can profit by unilaterally deviating. Anything above 0 is how much a
perfect adversary would take from us.

We compute the best response EXACTLY rather than approximately. Kuhn Poker gives
each player only 6 information sets with 2 actions each, so there are just
2^6 = 64 pure strategies per player. Enumerating all of them is instant and
leaves no room for a subtle bug in a recursive best-response routine — worth the
brute force when the number is this small.
"""

from __future__ import annotations
import itertools
import numpy as np

from kuhn import (
    ACTIONS, DEALS, CHANCE_PROB, PASS, BET,
    is_terminal, current_player, terminal_utility, infoset_key,
)

# The 6 information sets each player actually acts at
P0_INFOSETS = ["J", "Q", "K", "Jpb", "Qpb", "Kpb"]
P1_INFOSETS = ["Jp", "Qp", "Kp", "Jb", "Qb", "Kb"]


def _expected_value(
    pure_strategy: dict[str, int],
    br_player: int,
    opponent: dict[str, np.ndarray],
) -> float:
    """
    Expected utility TO br_player when br_player plays a fixed pure strategy and
    the opponent plays their (mixed) strategy. Averaged over all 6 deals.
    """
    total = 0.0
    for cards in DEALS:
        total += CHANCE_PROB * _walk(cards, "", pure_strategy, br_player, opponent)
    return total


def _walk(
    cards: tuple[int, int],
    history: str,
    pure_strategy: dict[str, int],
    br_player: int,
    opponent: dict[str, np.ndarray],
) -> float:
    if is_terminal(history):
        util_p1 = terminal_utility(history, cards)
        return util_p1 if br_player == 0 else -util_p1

    turn = current_player(history)
    key = infoset_key(cards[turn], history)

    if turn == br_player:
        # deterministic: the pure strategy dictates exactly one action
        action = ACTIONS[pure_strategy[key]]
        return _walk(cards, history + action, pure_strategy, br_player, opponent)

    # opponent node: average over their mixed strategy
    sigma = opponent.get(key, np.ones(len(ACTIONS)) / len(ACTIONS))
    value = 0.0
    for i, action in enumerate(ACTIONS):
        if sigma[i] > 0:
            value += sigma[i] * _walk(
                cards, history + action, pure_strategy, br_player, opponent
            )
    return value


def best_response_value(br_player: int, opponent: dict[str, np.ndarray]) -> float:
    """
    Max utility br_player can achieve against a FIXED opponent strategy.
    Brute-forces all 2^6 = 64 pure strategies.
    """
    infosets = P0_INFOSETS if br_player == 0 else P1_INFOSETS
    best = -np.inf

    for assignment in itertools.product([0, 1], repeat=len(infosets)):
        pure = dict(zip(infosets, assignment))
        value = _expected_value(pure, br_player, opponent)
        if value > best:
            best = value

    return float(best)


def exploitability(profile: dict[str, np.ndarray]) -> float:
    """
    NashConv: total amount both players could gain by best-responding.
    Zero exactly at Nash equilibrium.
    """
    br0 = best_response_value(0, profile)
    br1 = best_response_value(1, profile)
    return br0 + br1


def game_value_to_p1(profile: dict[str, np.ndarray]) -> float:
    """Expected value to player 1 when BOTH players follow `profile`."""
    total = 0.0
    for cards in DEALS:
        total += CHANCE_PROB * _walk_both(cards, "", profile)
    return total


def _walk_both(cards: tuple[int, int], history: str, profile: dict[str, np.ndarray]) -> float:
    if is_terminal(history):
        return terminal_utility(history, cards)

    turn = current_player(history)
    key = infoset_key(cards[turn], history)
    sigma = profile.get(key, np.ones(len(ACTIONS)) / len(ACTIONS))

    value = 0.0
    for i, action in enumerate(ACTIONS):
        if sigma[i] > 0:
            value += sigma[i] * _walk_both(cards, history + action, profile)
    return value
