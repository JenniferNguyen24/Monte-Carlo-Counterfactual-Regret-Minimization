"""
Môi trường game Kuhn Poker
Kuhn Poker — the canonical imperfect-information benchmark game.

Rules
-----
- Deck of 3 cards: J(0) < Q(1) < K(2)
- Each player antes 1 chip and is dealt one private card
- Player 1 acts first: pass (check) or bet (1 chip)
    - P1 passes:
        - P2 passes  -> showdown for a pot of 2   (winner nets +1)
        - P2 bets    -> P1 may fold (nets -1) or call (showdown, pot 4, +/-2)
    - P1 bets:
        - P2 folds   -> P1 nets +1
        - P2 calls   -> showdown for a pot of 4   (winner nets +/-2)

This game has 12 information sets for each history setting. 
And for each history setting, we have two available actions after it. 

Nash equilibrium has been solved analytically with calculus, which it converges
in the range x in [0, 1/3]. I may express the equilibrium as follow: 
-----------------------------------------------------------------------
For P1, this person has six information sets, which are: 
- Turn 1: 
    1. card J, history ""    : bet with prob  x
    2. card Q, history ""    : always pass
    3. card K, history ""    : bet with prob  3*x
- Turn 3: 
    4. card J, history "pb"  : always check        
    5. card Q, history "pb"  : call with prob x + 1/3
    6. card K, history "pb"  : always call

For P2, this person also has six information sets, which are:
    1. card J, history "p"   : bet with prob 1/3
    2. card Q, history "p"   : always pass
    3. card K, history "p"   : always bet
    4. card J, history "b"   : always fold
    5. card Q, history "b"   : call with prob 1/3
    6. card K, history "b"   : always call

Because player 1 always acts first, she discloses her circumstances to player 2 beforehand, 
that is the reason why player 2 is at a better advantage. 

It has been proved, as I remember from the original that we reach regret matching,
the game value for player 1 is -1/18. Meaning this person will lose 1/18 in the long run 
even if they play optimally with the Nash equilibrium strategy.

Game value to player 1 at equilibrium:  -1/18  ~= -0.0556

"""

from __future__ import annotations
import itertools

# Actions
PASS = "p"   # check / fold
BET = "b"    # bet / call
ACTIONS = [PASS, BET]

N_CARDS = 3
CARD_NAMES = {0: "J", 1: "Q", 2: "K"}

# All 6 possible deals (ordered: card to P1, card to P2)

# This part of the code will delegate cards to players
DEALS = list(itertools.permutations(range(N_CARDS), 2))

# The probability of each deals are equally distributed with prob of 1/6. 
CHANCE_PROB = 1.0 / len(DEALS)

# The terminal histories (information sets) are:
TERMINAL = {"pp", "bp", "pbp", "bb", "pbb"}


GAME_VALUE_P1 = -1.0 / 18.0   # exact equilibrium value to player 1


def is_terminal(history: str) -> bool:
    return history in TERMINAL


def current_player(history: str) -> int:
    """
    0 = player 1, 1 = player 2. 
    There turns are determined purely by history length.
    """
    return len(history) % 2

# Side note cho ai đọc đến đây
# Đây là phần tính toán hàm payoff hoặc utility cho mỗi người chơi
# Phải rõ rằng khi terminal history được xác định, thì sẽ có một người thắng và một người thua, và utility
# mới được trả về nút lá, sau đó update đệ quy lên các nút (thật ra là information sets) cha. 
def terminal_utility(history: str, cards: tuple[int, int]) -> float:

    """Net chips won by PLAYER 1 (player 0). Zero-sum: player 2 gets the negative."""
    p1_card, p2_card = cards
    p1_wins_showdown = p1_card > p2_card

    if history == "pp":            # both check -> showdown, pot of 2
        return 1.0 if p1_wins_showdown else -1.0
    if history == "bp":            # P1 bet, P2 folded
        return 1.0
    if history == "pbp":           # P1 checked, P2 bet, P1 folded
        return -1.0
    if history in ("bb", "pbb"):   # a bet was called -> showdown, pot of 4
        return 2.0 if p1_wins_showdown else -2.0

    raise ValueError(f"This is not a terminal history: {history!r}")


# The key to determine the information set = Card ID of current player + history 
def infoset_key(card: int, history: str) -> str:
    """
    An information set is everything the acting player can actually observe:

    1. Their OWN card
    2. The public betting history. 
    The opponents' card is not revealed, which makes this imperfect information.
    """
    return f"{CARD_NAMES[card]}{history}"



# Iterate through all possible information sets for both players.
def all_infosets() -> list[str]:
    """The 12 information sets of Kuhn Poker (6 per player)."""
    keys = []
    for card in range(N_CARDS):
        for history in ("", "pb"):      # player 1 decision points
            keys.append(infoset_key(card, history))
        for history in ("p", "b"):      # player 2 decision points
            keys.append(infoset_key(card, history))
    return sorted(keys)


def analytical_nash(alpha: float = 1.0 / 3.0) -> dict[str, list[float]]:
    """
    Phần này là để validate liệu xem cái solution cuối cùng có hội tụ về Nash hay không
    Nhắc lại, Nash là solution cho trò chơi này, dưới dạng xác suất P(pass, bet) cho
    mỗi information set  
    """
    if not (0.0 <= alpha <= 1.0 / 3.0 + 1e-12):
        raise ValueError("alpha must lie in [0, 1/3]")

    return {
        # ---- player 1 ----
        "J":   [1 - alpha,           alpha],            # bluff-bet the worst card
        "Q":   [1.0,                 0.0],              # never bet the middle card
        "K":   [1 - 3 * alpha,       3 * alpha],        # value-bet the best card
        "Jpb": [1.0,                 0.0],              # always fold J to a bet
        "Qpb": [1 - (alpha + 1/3),   alpha + 1/3],      # sometimes call with Q
        "Kpb": [0.0,                 1.0],              # always call with K
        # ---- player 2 ----
        "Jp":  [2/3,                 1/3],              # bluff 1/3 of the time
        "Qp":  [1.0,                 0.0],
        "Kp":  [0.0,                 1.0],
        "Jb":  [1.0,                 0.0],              # always fold J
        "Qb":  [2/3,                 1/3],              # call 1/3 of the time
        "Kb":  [0.0,                 1.0],              # always call
    }

