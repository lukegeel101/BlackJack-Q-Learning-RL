"""
Blackjack agents, strategy tables and network architectures.

  Agent 1: FlatBetBasicStrategyAgent
    Multi-deck H17 basic strategy, flat bet, ignores the count.

  Agent 2: CountingBasicStrategyAgent
    Basic strategy + Hi-Lo index plays (Illustrious 18, Fab 4 surrender and a
    few extras) with a 1-50 bet ramp on the pre-deal true count.

  Agent 3: DQNCardCountingAgent
    Agent 2's bet ramp. Plays basic+indices unless a Q-network that sees the
    unseen-card composition prefers another action by a margin.

  Agent 4: IntegratedCardCountingAgent
    Bets from a composition-conditional EV estimate (BetValueNet) and plays
    like Agent 3 with the solver-distilled network.

Every agent exposes `get_bet(pre)` (called with BlackjackEnv.begin_round()'s
pre-deal information) and `get_action(state)`.
"""

import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cardCounting import HIT, STAND, DOUBLE, SPLIT, SURRENDER

# Surrender-with-fallback markers used in the basic-strategy tables. The
# chart distinguishes between "surrender if allowed, else <X>" cells. When
# the lookup returns one of these tuples, basic_strategy_action emits
# SURRENDER if the hand is still surrender-eligible (2 cards, un-split,
# only hand in play); otherwise it emits the fallback.
SR_H = (SURRENDER, HIT)     # "Uh" -- surrender if allowed else hit
SR_S = (SURRENDER, STAND)   # "Us" -- surrender if allowed else stand
SR_P = (SURRENDER, SPLIT)   # "Usp" -- surrender if allowed else split

# All 13 ranks exposed to the DQN separately. 10/J/Q/K are mechanically
# identical in blackjack but we expose them as four distinct features so
# the network can observe the exact composition of the remaining shoe.
FEATURE_CARD_VALUES = ['2', '3', '4', '5', '6', '7', '8', '9',
                       '10', 'J', 'Q', 'K', 'A']


# ---------------------------------------------------------------------------
# Basic strategy tables -- multi-deck, dealer hits soft 17, double-after-split
# ---------------------------------------------------------------------------

HARD_STRATEGY = {
    21: {d: STAND for d in range(2, 12)},
    20: {d: STAND for d in range(2, 12)},
    19: {d: STAND for d in range(2, 12)},
    18: {d: STAND for d in range(2, 12)},
    17: {2: STAND, 3: STAND, 4: STAND, 5: STAND, 6: STAND, 7: STAND, 8: STAND, 9: STAND, 10: STAND, 11: SR_S}, # 17 vs A: Us (surrender else stand)
    16: {2: STAND, 3: STAND, 4: STAND, 5: STAND, 6: STAND, 7: HIT,   8: HIT,   9: SR_H,  10: SR_H, 11: SR_H}, # 16 vs 9, 10, A: Uh (surrender else hit)
    15: {2: STAND, 3: STAND, 4: STAND, 5: STAND, 6: STAND, 7: HIT,   8: HIT,   9: HIT,   10: SR_H, 11: SR_H}, # 15 vs 10, A: Uh
    14: {2: STAND, 3: STAND, 4: STAND, 5: STAND, 6: STAND, 7: HIT,   8: HIT,   9: HIT,   10: HIT,  11: HIT},
    13: {2: STAND, 3: STAND, 4: STAND, 5: STAND, 6: STAND, 7: HIT,   8: HIT,   9: HIT,   10: HIT,  11: HIT},
    12: {2: HIT,   3: HIT,   4: STAND, 5: STAND, 6: STAND, 7: HIT,   8: HIT,   9: HIT,   10: HIT,  11: HIT},
    11: {d: DOUBLE for d in range(2, 12)},
    10: {2: DOUBLE, 3: DOUBLE, 4: DOUBLE, 5: DOUBLE, 6: DOUBLE, 7: DOUBLE, 8: DOUBLE, 9: DOUBLE, 10: HIT,    11: HIT},
    9:  {2: HIT,    3: DOUBLE, 4: DOUBLE, 5: DOUBLE, 6: DOUBLE, 7: HIT,    8: HIT,    9: HIT,    10: HIT,   11: HIT},
    8:  {d: HIT for d in range(2, 12)},
    7:  {d: HIT for d in range(2, 12)},
    6:  {d: HIT for d in range(2, 12)},
    5:  {d: HIT for d in range(2, 12)},
    4:  {d: HIT for d in range(2, 12)},
}

SOFT_STRATEGY = {
    21: {d: STAND for d in range(2, 12)},
    20: {d: STAND for d in range(2, 12)},
    # H17: soft 19 vs 6 is "Ds" -- double if allowed else stand.
    # The DOUBLE here falls through to STAND if we're past the first 2 cards.
    19: {2: STAND, 3: STAND, 4: STAND, 5: STAND, 6: DOUBLE, 7: STAND, 8: STAND, 9: STAND, 10: STAND, 11: STAND},
    18: {2: DOUBLE, 3: DOUBLE, 4: DOUBLE, 5: DOUBLE, 6: DOUBLE, 7: STAND,  8: STAND,  9: HIT,    10: HIT,   11: HIT},
    17: {2: HIT,    3: DOUBLE, 4: DOUBLE, 5: DOUBLE, 6: DOUBLE, 7: HIT,    8: HIT,    9: HIT,    10: HIT,   11: HIT},
    16: {2: HIT,    3: HIT,    4: DOUBLE, 5: DOUBLE, 6: DOUBLE, 7: HIT,    8: HIT,    9: HIT,    10: HIT,   11: HIT},
    15: {2: HIT,    3: HIT,    4: DOUBLE, 5: DOUBLE, 6: DOUBLE, 7: HIT,    8: HIT,    9: HIT,    10: HIT,   11: HIT},
    14: {2: HIT,    3: HIT,    4: HIT,    5: DOUBLE, 6: DOUBLE, 7: HIT,    8: HIT,    9: HIT,    10: HIT,   11: HIT},
    13: {2: HIT,    3: HIT,    4: HIT,    5: DOUBLE, 6: DOUBLE, 7: HIT,    8: HIT,    9: HIT,    10: HIT,   11: HIT},
}

# Keyed by the pair's card.value string. 10/J/Q/K all stand (don't split 10s).
PAIR_STRATEGY = {
    'A':  {d: SPLIT for d in range(2, 12)},
    '10': {d: STAND for d in range(2, 12)},
    'K':  {d: STAND for d in range(2, 12)},
    'Q':  {d: STAND for d in range(2, 12)},
    'J':  {d: STAND for d in range(2, 12)},
    '9':  {2: SPLIT, 3: SPLIT, 4: SPLIT, 5: SPLIT, 6: SPLIT, 7: STAND, 8: SPLIT, 9: SPLIT, 10: STAND, 11: STAND},
    # 8,8 vs A: Usp (surrender else split)
    '8':  {2: SPLIT, 3: SPLIT, 4: SPLIT, 5: SPLIT, 6: SPLIT, 7: SPLIT, 8: SPLIT, 9: SPLIT, 10: SPLIT, 11: SR_P},
    '7':  {2: SPLIT, 3: SPLIT, 4: SPLIT, 5: SPLIT, 6: SPLIT, 7: SPLIT, 8: HIT,   9: HIT,   10: HIT,  11: HIT},
    '6':  {2: SPLIT, 3: SPLIT, 4: SPLIT, 5: SPLIT, 6: SPLIT, 7: HIT,   8: HIT,   9: HIT,   10: HIT,  11: HIT},
    '5':  {2: DOUBLE, 3: DOUBLE, 4: DOUBLE, 5: DOUBLE, 6: DOUBLE, 7: DOUBLE, 8: DOUBLE, 9: DOUBLE, 10: HIT,    11: HIT},
    '4':  {2: HIT,   3: HIT,   4: HIT,   5: SPLIT, 6: SPLIT, 7: HIT,   8: HIT,   9: HIT,   10: HIT,  11: HIT},
    '3':  {2: SPLIT, 3: SPLIT, 4: SPLIT, 5: SPLIT, 6: SPLIT, 7: SPLIT, 8: HIT,   9: HIT,   10: HIT,  11: HIT},
    '2':  {2: SPLIT, 3: SPLIT, 4: SPLIT, 5: SPLIT, 6: SPLIT, 7: SPLIT, 8: HIT,   9: HIT,   10: HIT,  11: HIT},
}


def _resolve_surrender(action, state) -> int:
    """If `action` is a SR_* tuple, return SURRENDER when surrender is legal
    on this state; otherwise return the fallback. Pass-through for ints."""
    if not isinstance(action, tuple):
        return action
    primary, fallback = action
    # Late surrender: only the very first action, on the original 2-card,
    # un-split hand. The env enforces this; the chart assumes it too.
    player_hand = state['player_hand']
    num_cards = len(player_hand.cards)
    can_surrender = (num_cards == 2 and not player_hand.is_splitted)
    return primary if can_surrender else fallback


def basic_strategy_action(state) -> int:
    """Return the basic-strategy action for `state`.

    Handles legality: if the chart says DOUBLE/SPLIT but they aren't allowed
    here (already hit, or not a pair), falls back to the standard alternative
    (HIT for hard hands, STAND for soft hands when "Ds" is not allowed).
    Surrender cells in the chart are stored as (SURRENDER, fallback) tuples
    and get resolved against the current hand's surrender eligibility.
    """
    player_hand = state['player_hand']
    player_value = state['player_value']
    dealer_up_card = state['dealer_up_card']
    is_soft = state['is_soft']
    can_split = state['can_split']
    num_cards = len(player_hand.cards)

    if can_split and num_cards == 2:
        pair_key = player_hand.cards[0].value
        action = PAIR_STRATEGY.get(pair_key, {}).get(dealer_up_card, HIT)
    elif is_soft:
        action = SOFT_STRATEGY.get(player_value, {}).get(dealer_up_card, HIT)
    else:
        action = HARD_STRATEGY.get(player_value, {}).get(dealer_up_card, HIT)

    action = _resolve_surrender(action, state)
    return _legalize(action, state)


def _legalize(action, state) -> int:
    """Replace a chart action that is not legal in `state` with the chart's
    own fallback.

    DOUBLE after the first two cards: only soft 18 and soft 19 are "Ds"
    (double, else stand). Every other doubling cell, including soft 13-17,
    is "double, else hit".
    """
    num_cards = len(state['player_hand'].cards)
    if action == DOUBLE and num_cards != 2:
        if state['is_soft'] and state['player_value'] >= 18:
            return STAND
        return HIT
    if action == SPLIT and not (state['can_split'] and num_cards == 2):
        return HIT
    return action


# ---------------------------------------------------------------------------
# Hi-Lo index plays
# ---------------------------------------------------------------------------
#
# Play indices and surrender indices are separate decisions and are kept in
# separate tables. A play index chooses between hit, stand, double and split;
# it must never replace a surrender. (An earlier version let "stand on 16 v
# 10 at TC >= 0" override the chart's surrender, which cost about 0.04 units
# every time it fired.)
#
# Each play entry: key -> (threshold, deviation_action, comparison)
#   comparison='ge' -> take the deviation when true_count >= threshold
#   comparison='lt' -> take the deviation when true_count <  threshold
# Otherwise the basic-strategy action stands.

ILLUSTRIOUS_18 = {
    # Keyed by (hard total, dealer upcard, False). H17, multi-deck.
    # "11 vs A double" is omitted because H17 basic strategy already doubles.
    (16, 10, False): (0,  STAND,  'ge'),    # only reached when surrender is off
    (15, 10, False): (4,  STAND,  'ge'),
    (10, 10, False): (4,  DOUBLE, 'ge'),
    (12, 3,  False): (2,  STAND,  'ge'),
    (12, 2,  False): (3,  STAND,  'ge'),
    (9,  2,  False): (1,  DOUBLE, 'ge'),
    (10, 11, False): (4,  DOUBLE, 'ge'),
    (9,  7,  False): (3,  DOUBLE, 'ge'),
    (16, 9,  False): (5,  STAND,  'ge'),
    (13, 2,  False): (-1, HIT,    'lt'),
    (12, 4,  False): (0,  HIT,    'lt'),
    (12, 5,  False): (-2, HIT,    'lt'),
    (12, 6,  False): (-1, HIT,    'lt'),
    (13, 3,  False): (-2, HIT,    'lt'),

    # Further hard-hand indices. The 13/14 v 4-6 hit indices sit deep in
    # negative counts; looser values hit hands the exact solver stands on.
    (16, 8,  False): (4,  STAND,  'ge'),
    (13, 4,  False): (-3, HIT,    'lt'),
    (14, 4,  False): (-5, HIT,    'lt'),
    (14, 5,  False): (-6, HIT,    'lt'),
    (14, 6,  False): (-7, HIT,    'lt'),
}

# Late-surrender indices for hard totals: surrender when true_count >= value.
# Cells not listed follow the chart at every count (16 v A, 17 v A and
# 8,8 v A always surrender; everything else never does).
SURRENDER_INDICES = {
    (14, 10): 3,
    (15, 9):  2,
    (15, 10): 0,
    (15, 11): -1,
    (16, 9):  0,
    (16, 10): -3,
}


# Soft-hand deviations, keyed by (soft total, dealer upcard, True). DOUBLE
# falls back to STAND when doubling is not legal ("Ds").
SOFT_DEVIATIONS = {
    (19, 4, True):  (3, DOUBLE, 'ge'),
    (19, 5, True):  (1, DOUBLE, 'ge'),
    (18, 2, True):  (1, DOUBLE, 'ge'),
}


PAIR_DEVIATIONS = {
    # (pair card value, dealer upcard): (threshold, deviation_action, comparison)
    ('10', 5): (5, SPLIT, 'ge'),
    ('10', 6): (4, SPLIT, 'ge'),
    ('J',  5): (5, SPLIT, 'ge'),
    ('J',  6): (4, SPLIT, 'ge'),
    ('Q',  5): (5, SPLIT, 'ge'),
    ('Q',  6): (4, SPLIT, 'ge'),
    ('K',  5): (5, SPLIT, 'ge'),
    ('K',  6): (4, SPLIT, 'ge'),
    ('10', 4): (6, SPLIT, 'ge'),
    ('J',  4): (6, SPLIT, 'ge'),
    ('Q',  4): (6, SPLIT, 'ge'),
    ('K',  4): (6, SPLIT, 'ge'),
    ('9', 11): (3, SPLIT, 'ge'),
    ('9',  7): (3, SPLIT, 'ge'),
    ('7',  8): (4, SPLIT, 'ge'),
    ('6',  7): (5, SPLIT, 'ge'),
    ('2',  8): (4, SPLIT, 'ge'),
    ('3',  8): (4, SPLIT, 'ge'),
}


def _deviation_triggers(threshold, comparison, true_count) -> bool:
    if comparison == 'ge':
        return true_count >= threshold
    if comparison == 'lt':
        return true_count < threshold
    return False


def _can_surrender(state) -> bool:
    hand = state['player_hand']
    return len(hand.cards) == 2 and not hand.is_splitted


def basic_strategy_with_deviations(state) -> int:
    """Basic strategy plus Hi-Lo index plays.

    The play decision (hit/stand/double/split) and the surrender decision
    are made separately:

      1. Look up the chart cell. A "surrender, else X" cell contributes X as
         the play action and marks the cell as a chart surrender.
      2. Apply the play index for the cell, if any.
      3. If surrender is legal, surrender when the cell's surrender index
         says so (or, with no index, when the chart does). Otherwise play.
    """
    player_hand = state['player_hand']
    player_value = state['player_value']
    upcard = state['dealer_up_card']
    is_soft = state['is_soft']
    tc = state['true_count']
    num_cards = len(player_hand.cards)
    is_pair = state['can_split'] and num_cards == 2

    if is_pair:
        pair_value = player_hand.cards[0].value
        chart = PAIR_STRATEGY.get(pair_value, {}).get(upcard, HIT)
        rule = PAIR_DEVIATIONS.get((pair_value, upcard))
    elif is_soft:
        chart = SOFT_STRATEGY.get(player_value, {}).get(upcard, HIT)
        rule = SOFT_DEVIATIONS.get((player_value, upcard, True))
    else:
        chart = HARD_STRATEGY.get(player_value, {}).get(upcard, HIT)
        rule = ILLUSTRIOUS_18.get((player_value, upcard, False))

    chart_surrenders = isinstance(chart, tuple)
    play = chart[1] if chart_surrenders else chart
    if rule is not None:
        threshold, dev_action, comparison = rule
        if _deviation_triggers(threshold, comparison, tc):
            play = dev_action

    if _can_surrender(state) and not is_soft:
        surrender = chart_surrenders
        # A hard total follows its surrender index unless the pair is
        # being split.
        index = SURRENDER_INDICES.get((player_value, upcard))
        if index is not None and play != SPLIT:
            surrender = tc >= index
        if surrender:
            return SURRENDER

    return _legalize(play, state)


# ---------------------------------------------------------------------------
# Bet ramp shared by Agent 2 and Agent 3
# ---------------------------------------------------------------------------

def count_based_bet(true_count: float, unit: int = 50, max_units: int = 50) -> int:
    """Spread the bet by true count.

    Default ramp is a 1-50 spread (min = 1 unit, max = 50 units) -- matches
    a typical high-limit table where the minimum is $50 and the max is
    $2,500. The ramp doubles each unit of TC until 5, then climbs more
    slowly, and is capped at `max_units` no matter how high the count goes.

      TC <= 1: 1 unit       TC = 5: 16 units      TC = 8: 40 units
      TC =  2: 2 units      TC = 6: 24 units      TC >= 9: max_units (50)
      TC =  3: 4 units      TC = 7: 32 units
      TC =  4: 8 units

    We FLOOR the true count first, so TC = 1.99 still bets 1 unit while
    TC = 2.0 bets 2 units.
    """
    tc = int(np.floor(true_count))
    if tc <= 1:
        units = 1
    elif tc == 2:
        units = 2
    elif tc == 3:
        units = 4
    elif tc == 4:
        units = 8
    elif tc == 5:
        units = 16
    elif tc == 6:
        units = 24
    elif tc == 7:
        units = 32
    elif tc == 8:
        units = 40
    else:
        units = max_units
    return unit * max(1, min(units, max_units))


# ---------------------------------------------------------------------------
# Composition-aware BETTING
# ---------------------------------------------------------------------------
#
# A Hi-Lo true count is a 1-D, lossy compression of the shoe: it sums the
# +1/-1 card tags and divides by decks remaining. Two shoes with the SAME
# true count can have materially different actual EVs (e.g. ace-rich vs
# low-card-rich). Since a counter's edge is mostly in the BET (sizing up
# when the shoe is favorable), a model that sees the full rank composition
# can, in principle, size bets on a strictly better estimate of the next
# round's EV than the true count -- capturing the betting-correlation gap
# Hi-Lo leaves on the table.
#
# BetValueNet regresses the realized per-unit result of the *upcoming*
# round from the PRE-DEAL shoe composition. Its prediction is a
# composition-conditional EV estimate used to drive the bet ramp.

_INITIAL_TOTAL_CARDS_BET = 8 * 52  # 416 for the default 8-deck shoe
BET_INPUT_DIM = len(FEATURE_CARD_VALUES) + 2  # 13 rank fractions + pen + remaining


def bet_features_from_composition(card_count, cards_remaining,
                                  total_cards=_INITIAL_TOTAL_CARDS_BET):
    """Pre-deal betting features from the remaining-shoe composition.

    13 per-rank fractions (P[next card is this rank]) + penetration
    (0 fresh, ->1 at the cut card) + fraction of the shoe still unseen.
    Deliberately does NOT include the Hi-Lo count: the net gets only the
    raw composition, from which the count is derivable -- so any edge it
    shows over the count is information the count throws away.
    """
    total = max(int(cards_remaining), 1)
    feats = [card_count.get(v, 0) / total for v in FEATURE_CARD_VALUES]
    feats.append(1.0 - total / total_cards)
    feats.append(total / total_cards)
    return np.array(feats, dtype=np.float32)


def pre_deal_bet_features(pre):
    """Betting features from BlackjackEnv.begin_round()'s pre-deal dict.
    Returns None when the dict carries no composition."""
    feats = pre.get('pre_bet_features')
    if feats is None and 'cards_remaining' in pre:
        feats = bet_features_from_composition(
            pre['card_distribution'], pre['cards_remaining'],
            pre.get('total_cards', _INITIAL_TOTAL_CARDS_BET))
    return feats


class BetValueNet(nn.Module):
    """Small MLP: pre-deal composition -> expected per-unit round result."""

    INPUT_DIM = BET_INPUT_DIM

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(self.INPUT_DIM, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.fc3(h).squeeze(-1)      # (B,)


def load_bet_value_net(path, device='cpu'):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    sd = ckpt['net']
    # Infer hidden width from the first layer so any-width checkpoints load.
    hidden = int(sd['fc1.weight'].shape[0])
    net = BetValueNet(hidden_dim=hidden).to(device)
    net.load_state_dict(sd)
    net.eval()
    ramp = ckpt.get('ramp', {'ev_lo': -0.01, 'ev_hi': 0.03})
    return net, ramp


def composition_based_bet(pred_ev, ramp, unit=50, max_units=50):
    """Map a predicted per-unit EV to a bet.

    Two ramp styles are supported:

    * **quantile-mapped** (preferred; `ramp['ev_edges']` present): the bet
      SIZE DISTRIBUTION is copied exactly from the Hi-Lo ramp -- same min,
      max, mean and total wagered -- but each bet level is assigned by
      predicted-EV rank rather than by true count. This is the deployable
      form of the rank-matched comparison: identical risk profile, better
      allocation, so a profit difference reflects signal quality alone. It
      also removes the free parameters a hand-tuned linear ramp needs
      (which mis-calibrated out-of-sample and doubled the average bet).

    * **linear** (legacy fallback): ramp linearly from 1 unit at `ev_lo`
      to `max_units` at `ev_hi`.
    """
    ev = float(pred_ev)
    edges = ramp.get('ev_edges')
    if edges is not None:
        tbl = ramp['ev_units']
        i = int(np.searchsorted(np.asarray(edges, dtype=np.float64), ev,
                                side='right')) - 1
        i = max(0, min(i, len(tbl) - 1))
        return unit * int(tbl[i])
    ev_lo, ev_hi = ramp['ev_lo'], ramp['ev_hi']
    frac = (ev - ev_lo) / max(ev_hi - ev_lo, 1e-9)
    units = 1.0 + frac * (max_units - 1)
    units = int(round(min(max(units, 1.0), float(max_units))))
    return unit * units


def calibrate_quantile_ramp(pred_ev, hilo_bets, unit=50):
    """Build a quantile-mapped ramp: reproduce the Hi-Lo bet distribution
    exactly, but allocate the bet sizes by predicted-EV rank.

    Returns {'ev_edges': ascending EV thresholds,
             'ev_units': units for each threshold bucket}.
    """
    pred_ev = np.asarray(pred_ev, dtype=np.float64)
    units = np.rint(np.asarray(hilo_bets, dtype=np.float64) / unit).astype(int)

    # Give the largest Hi-Lo bets to the highest predicted EVs.
    order = np.argsort(-pred_ev, kind='stable')
    assigned = np.empty_like(units)
    assigned[order] = np.sort(units)[::-1]

    edges, tbl = [], []
    for lv in np.unique(assigned):                      # ascending
        edges.append(float(pred_ev[assigned == lv].min()))
        tbl.append(int(lv))
    edges[0] = -float('inf')                            # catch-all below
    return {'ev_edges': edges, 'ev_units': tbl}


class CompositionBettingAgent:
    """A card counter whose PLAY is basic strategy + Illustrious-18 (same as
    Agent 2), but whose BET is sized off a composition-aware EV estimate
    (BetValueNet) instead of the Hi-Lo true count. Isolates the betting
    lever -- the part of card counting that actually carries the edge."""

    name = "Composition Betting"

    def __init__(self, model_path, device=None, unit: int = 50,
                 max_units: int = 50):
        self.device = pick_device(device)
        self.unit = unit
        self.max_units = max_units
        self.net, self.ramp = load_bet_value_net(model_path, device=self.device)

    def predict_ev(self, state) -> float:
        feats = pre_deal_bet_features(state)
        if feats is None:
            return 0.0
        with torch.no_grad():
            t = torch.from_numpy(np.asarray(feats, dtype=np.float32)).to(self.device)
            return float(self.net(t).item())

    def get_bet(self, state) -> int:
        return composition_based_bet(self.predict_ev(state), self.ramp,
                                     self.unit, self.max_units)

    def get_action(self, state) -> int:
        return basic_strategy_with_deviations(state)


# ---------------------------------------------------------------------------
# Agent 4: both learned models in one player
# ---------------------------------------------------------------------------

class IntegratedCardCountingAgent:
    """Both composition-aware models in a single player -- the culmination
    of the two separate investigations:

      * BET  -- sized by BetValueNet's composition-conditional EV estimate
        (betting correlation 0.75 vs Hi-Lo's 0.70 against Monte-Carlo
        ground-truth EV), mapped through a quantile ramp so the bet-size
        DISTRIBUTION is identical to the Hi-Lo counter's. Same risk, same
        average bet, better allocation.

      * PLAY -- basic strategy + Illustrious-18 by default, with the
        solver-distilled net (`dqn_agent_distilled.pt`) allowed to override
        when it is at least `deviation_margin` better in exact EV. That net
        is trained on expectimax EVs, so unlike the RL DQN its overrides
        REDUCE regret vs basic+I18 (EV-loss 0.0011 vs 0.0016 held-out) on
        the ~2.5% of hands where the exact composition makes basic wrong.

    Both levers are the composition-aware version of what a professional
    Hi-Lo counter does by hand.
    """

    name = "Integrated (composition bet + distilled play)"

    def __init__(self,
                 bet_model_path: str,
                 play_model_path: str,
                 device=None,
                 unit: int = 50,
                 max_units: int = 50,
                 deviation_margin: float = 0.05):
        self.device = pick_device(device)
        self.unit = unit
        self.max_units = max_units
        self.bet_net, self.ramp = load_bet_value_net(bet_model_path,
                                                     device=self.device)
        # Reuse the hybrid play policy wholesale -- it already implements
        # "basic+I18 unless the net is confidently better", and tracks the
        # deviation counters.
        self._play = DQNCardCountingAgent(model_path=play_model_path,
                                          device=device, unit=unit,
                                          max_units=max_units,
                                          deviation_margin=deviation_margin)

    @property
    def decision_count(self):
        return self._play.decision_count

    @property
    def deviation_count(self):
        return self._play.deviation_count

    def predict_ev(self, state) -> float:
        feats = pre_deal_bet_features(state)
        if feats is None:
            # No pre-deal composition injected: fall back to the Hi-Lo bet.
            return None
        with torch.no_grad():
            t = torch.from_numpy(np.asarray(feats, dtype=np.float32)).to(self.device)
            return float(self.bet_net(t).item())

    def get_bet(self, state) -> int:
        ev = self.predict_ev(state)
        if ev is None:
            tc = state.get('pre_true_count', state['true_count'])
            return count_based_bet(tc, self.unit, self.max_units)
        return composition_based_bet(ev, self.ramp, self.unit, self.max_units)

    def get_action(self, state) -> int:
        return self._play.get_action(state)


# ---------------------------------------------------------------------------
# Agent 1: hardcoded basic strategy, flat bet, ignores the count
# ---------------------------------------------------------------------------

class FlatBetBasicStrategyAgent:
    name = "Flat-bet Basic Strategy"

    def __init__(self, flat_bet: int = 50):
        self.flat_bet = flat_bet

    def get_bet(self, state) -> int:
        return self.flat_bet

    def get_action(self, state) -> int:
        return basic_strategy_action(state)


# ---------------------------------------------------------------------------
# Agent 2: basic strategy + Hi-Lo count + Illustrious-18 deviations
# ---------------------------------------------------------------------------

class CountingBasicStrategyAgent:
    name = "Counting Basic Strategy"

    def __init__(self, unit: int = 50, max_units: int = 50):
        self.unit = unit
        self.max_units = max_units

    def get_bet(self, state) -> int:
        # IMPORTANT: bet on the PRE-deal count. state['true_count'] is the
        # POST-deal count (after the env dealt 3 cards), which is
        # anti-correlated with this hand's outcome -- low cards being
        # dealt makes the count tick up but also leaves the player with
        # a small total. The harness injects 'pre_true_count'.
        tc = state.get('pre_true_count', state['true_count'])
        return count_based_bet(tc, self.unit, self.max_units)

    def get_action(self, state) -> int:
        return basic_strategy_with_deviations(state)


# ---------------------------------------------------------------------------
# Agent 3: DQN that sees the full remaining-shoe composition
# ---------------------------------------------------------------------------

INPUT_DIM = 8 + 2 * len(FEATURE_CARD_VALUES)  # = 34 (8 game + 13 counts + 13 ratios)


class DQNNet(nn.Module):
    """Legacy scalar-Q DQN. Kept for backward compatibility with old saved
    checkpoints; new training uses DuelingQRDQN (QR-DQN RL training) or
    DuelingQNet (supervised distillation experiment)."""

    INPUT_DIM = INPUT_DIM
    OUTPUT_DIM = 5

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(self.INPUT_DIM, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, self.OUTPUT_DIM)

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

    def q_values(self, x):
        """For interface compatibility with DuelingQRDQN."""
        return self.forward(x)


class DuelingQRDQN(nn.Module):
    """Dueling Quantile-Regression DQN.

    Three improvements over the plain DQN, addressing the three failure
    modes we saw with scalar-Q:

    1. **Distributional (QR-DQN)**: instead of predicting a single
       Q-value per action, predict N quantiles of the RETURN DISTRIBUTION
       per action. Argmax for action selection still uses the mean of the
       quantiles, but the gradient updates now respect the full spread.
       This is the fix for vanilla DQN's "variance-aversion on doubles"
       failure -- a doubled $50 bet on 11 vs 10 has high reward variance,
       and a scalar-Q network downweights it. A distributional network
       can see "high mean despite high variance" and still pick it.

    2. **Dueling**: Q(s,a) = V(s) + (A(s,a) - mean_a A(s,a)). The value
       and advantage streams are learned separately, which gives the
       network a much easier time on state-only features (penetration,
       count, etc. mostly affect V) versus action-relative features
       (player vs dealer card relative to action). This is the
       "advantage framing" of #3: A(s,a) is now an explicit output the
       network can learn to nudge separately from V(s).

    3. (Tied to training, not architecture: n-step returns and Polyak
       target updates -- see train_dqn.py.)

    Input: 34-dim state (8 game + 13 per-rank counts + 13 per-rank ratios).
    Output: quantile tensor shape (batch, n_actions, n_quantiles).
    """

    INPUT_DIM = INPUT_DIM
    OUTPUT_DIM = 5         # n_actions
    # 8 quantiles is plenty for blackjack -- per-hand rewards take only a
    # handful of distinct values (lose bet, push, win, win-BJ, lose-bust-
    # double, etc.), so the quantile distribution doesn't need many bins.
    # The QR-Huber loss is O(N²), so going from 16 -> 8 cuts loss compute
    # 4x and lets us push more episodes through training.
    N_QUANTILES = 8

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(self.INPUT_DIM, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        # Dueling: separate value and advantage heads.
        self.value_head = nn.Linear(hidden_dim, self.N_QUANTILES)
        self.adv_head = nn.Linear(hidden_dim,
                                  self.OUTPUT_DIM * self.N_QUANTILES)

    def forward(self, x):
        """Returns quantile tensor: (batch, n_actions, n_quantiles)."""
        if x.dim() == 1:
            x = x.unsqueeze(0)
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        v = self.value_head(h).unsqueeze(1)                    # (B, 1, Q)
        a = self.adv_head(h).view(-1, self.OUTPUT_DIM,
                                  self.N_QUANTILES)            # (B, A, Q)
        a_mean = a.mean(dim=1, keepdim=True)                   # (B, 1, Q)
        # Standard dueling combination: Q = V + (A - mean_a A).
        return v + a - a_mean

    def q_values(self, x):
        """Mean Q-value per action: (batch, n_actions). The mean of the
        quantile distribution is the standard scalar-Q estimate."""
        return self.forward(x).mean(dim=2)


class DuelingQNet(nn.Module):
    """Dueling scalar-Q net used by the supervised-distillation trainer.

    The expectimax solver computes exact per-action EXPECTED VALUES, so
    the training signal is a vector of scalars (one EV per action), not
    a distribution over returns. There's no reason to spend network
    capacity on N quantile heads when every label is a delta -- a plain
    scalar Dueling Q-net is a better fit and trains a few times faster.

    Architecture:
        fc1: INPUT_DIM -> hidden_dim   (relu)
        fc2: hidden_dim -> hidden_dim  (relu)
        value_head: hidden_dim -> 1
        adv_head:   hidden_dim -> OUTPUT_DIM
        Q(s,a) = V(s) + (A(s,a) - mean_a A(s,a))

    The dueling split is still useful here: the V stream can specialize
    in penetration/count/composition (purely state-dependent factors that
    shift every action's EV together), and the A stream specializes in
    the action-relative shifts (which action wins for THIS hand).
    """

    INPUT_DIM = INPUT_DIM
    OUTPUT_DIM = 5

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(self.INPUT_DIM, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.value_head = nn.Linear(hidden_dim, 1)
        self.adv_head = nn.Linear(hidden_dim, self.OUTPUT_DIM)

    def forward(self, x):
        """Returns Q-values: (batch, n_actions)."""
        if x.dim() == 1:
            x = x.unsqueeze(0)
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        v = self.value_head(h)                                   # (B, 1)
        a = self.adv_head(h)                                     # (B, A)
        a_mean = a.mean(dim=1, keepdim=True)                     # (B, 1)
        return v + a - a_mean                                    # (B, A)

    def q_values(self, x):
        """Same as forward (kept for interface compat with QR-DQN)."""
        return self.forward(x)


def load_dqn_net(checkpoint_path: str, device='cpu'):
    """Load a DQN checkpoint, auto-detecting which architecture it was
    trained under.

    Three supported architectures:
      - Scalar-Q dueling Q (DuelingQNet) -- supervised-distillation default.
      - Distributional QR-DQN dueling (DuelingQRDQN) -- legacy RL trainer.
      - Plain scalar-Q (DQNNet) -- earliest checkpoints.

    Raises a clear error if the checkpoint's input dimension doesn't match
    the current feature spec (INPUT_DIM) -- you'll need to retrain.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device,
                            weights_only=False)
    state_dict = checkpoint.get('net', checkpoint) if isinstance(checkpoint, dict) else checkpoint

    # First-layer weight tells us the saved input dim; bail loudly if it
    # doesn't match the current feature spec.
    fc1_w = state_dict.get('fc1.weight')
    if fc1_w is not None and fc1_w.shape[1] != INPUT_DIM:
        raise RuntimeError(
            f"Checkpoint at {checkpoint_path} was trained with input dim "
            f"{fc1_w.shape[1]} but the current feature spec is {INPUT_DIM}. "
            f"Retrain it against the current feature spec.")

    # Infer the hidden width from the first layer so checkpoints trained at
    # any hidden_dim load correctly (backward compatible with the 128-wide
    # checkpoints -- fc1.weight is (hidden_dim, INPUT_DIM)).
    hidden_dim = int(fc1_w.shape[0]) if fc1_w is not None else 128

    has_value_head = any(k.startswith('value_head.') for k in state_dict)
    has_adv_head = any(k.startswith('adv_head.') for k in state_dict)
    if has_value_head and has_adv_head:
        # Dueling. Disambiguate quantile vs scalar by the adv_head out_features.
        # Scalar dueling: adv_head out = OUTPUT_DIM (5).
        # QR-DQN dueling:  adv_head out = OUTPUT_DIM * N_QUANTILES.
        adv_w = state_dict['adv_head.weight']
        if adv_w.shape[0] == DuelingQNet.OUTPUT_DIM:
            net = DuelingQNet(hidden_dim=hidden_dim).to(device)
        else:
            net = DuelingQRDQN(hidden_dim=hidden_dim).to(device)
    else:
        net = DQNNet(hidden_dim=hidden_dim).to(device)

    net.load_state_dict(state_dict)
    return net


_INITIAL_CARDS_PER_RANK = 32  # 8 decks * 4 suits
_INITIAL_TOTAL_CARDS = 8 * 52  # = 416


def state_features_np(state) -> np.ndarray:
    """Map an env state dict -> 34-dim float32 feature vector.

    Features (34 total):
      Game state (8):
        0  player_value / 21
        1  dealer_up_card / 11
        2  is_soft (0/1)
        3  can_split (0/1)
        4  num_cards / 10
        5  true_count, tanh-normalized (range roughly [-1, +1])
        6  penetration (0 = fresh shoe, ~0.84 = at the cut card)
        7  unseen cards / 416

      Per-rank counts (13), one per rank in [2,3,4,5,6,7,8,9,10,J,Q,K,A]:
        8..20  unseen count / 32

      Per-rank ratios (13), same order:
        21..33  unseen count / unseen total

    "Unseen" is the shoe plus the dealer's face-down hole card (see
    cardCounting.py). The features must never depend on which card the hole
    card is; tests/test_env.py checks that directly.
    """
    player_hand = state['player_hand']
    num_cards = len(player_hand.cards) if player_hand else 0

    dist = state.get('card_distribution') or {}
    total = sum(dist.values()) or 1

    feats = np.empty(INPUT_DIM, dtype=np.float32)
    feats[0] = state.get('player_value', 0) / 21.0
    feats[1] = state.get('dealer_up_card', 0) / 11.0
    feats[2] = 1.0 if state.get('is_soft', False) else 0.0
    feats[3] = 1.0 if state.get('can_split', False) else 0.0
    feats[4] = num_cards / 10.0
    feats[5] = np.tanh(state.get('true_count', 0.0) / 5.0)
    feats[6] = 1.0 - total / _INITIAL_TOTAL_CARDS
    feats[7] = total / _INITIAL_TOTAL_CARDS
    counts = [dist.get(v, 0) for v in FEATURE_CARD_VALUES]
    for i, c in enumerate(counts):
        feats[8 + i] = c / _INITIAL_CARDS_PER_RANK
        feats[21 + i] = c / total
    return feats


def state_to_features(state, device='cpu') -> torch.Tensor:
    """Torch view of state_features_np."""
    return torch.from_numpy(state_features_np(state)).to(device)


class NumpyQ:
    """Single-state Q-value inference in plain numpy.

    The agents forward one state per decision; at that batch size torch's
    per-call overhead dominates, so the weights are copied out once and the
    three small matrix products are done directly.
    """

    def __init__(self, net):
        sd = {k: v.detach().cpu().numpy().astype(np.float32)
              for k, v in net.state_dict().items()}
        self.w1, self.b1 = sd['fc1.weight'], sd['fc1.bias']
        self.w2, self.b2 = sd['fc2.weight'], sd['fc2.bias']
        self.dueling = 'value_head.weight' in sd
        if self.dueling:
            self.wv, self.bv = sd['value_head.weight'], sd['value_head.bias']
            self.wa, self.ba = sd['adv_head.weight'], sd['adv_head.bias']
            self.n_actions = net.OUTPUT_DIM
        else:
            self.w3, self.b3 = sd['fc3.weight'], sd['fc3.bias']

    def __call__(self, feats: np.ndarray) -> np.ndarray:
        h = np.maximum(self.w1 @ feats + self.b1, 0.0)
        h = np.maximum(self.w2 @ h + self.b2, 0.0)
        if not self.dueling:
            return self.w3 @ h + self.b3
        v = self.wv @ h + self.bv                       # (1,) or (Q,)
        a = (self.wa @ h + self.ba).reshape(self.n_actions, -1)   # (A, 1 or Q)
        q = v[None, :] + a - a.mean(axis=0, keepdims=True)
        return q.mean(axis=1)


def pick_device(prefer: Optional[str] = None) -> torch.device:
    """Pick a torch device. `prefer` overrides if given.

    The nets here are tiny (34 -> 128 -> 128 -> 5), so CPU is the default:
    per-call GPU launch overhead outweighs the arithmetic.
    """
    if prefer is not None:
        return torch.device(prefer)
    return torch.device('cpu')


def _valid_actions(state) -> list:
    # Split-aces hands: env forces STAND regardless of the action passed
    # in (no hit/double/resplit allowed by casino rule). So the only
    # action that maps to a meaningful play is STAND.
    hand = state.get('player_hand')
    if hand and getattr(hand, 'is_split_aces', False):
        return [STAND]

    valid = [HIT, STAND]
    if hand and len(hand.cards) == 2:
        valid.append(DOUBLE)
    if state.get('can_split', False):
        valid.append(SPLIT)
    # Late surrender: only on the very first action -- 2 cards, single
    # un-split hand. Matches the env's enforcement.
    if (hand
            and len(hand.cards) == 2
            and not hand.is_splitted):
        valid.append(SURRENDER)
    return valid


class DQNCardCountingAgent:
    """Agent 3. Hybrid: basic strategy + index plays by default; the network
    overrides an action when its Q-value for another legal action is at
    least `deviation_margin` higher.

    The network sees the unseen-card composition, so its overrides can be
    composition-dependent rather than count-dependent. Whether they help
    depends entirely on the network: an override is only as good as the
    Q-values behind it (see ACCURACY_FINDINGS.md).

    If `model_path` is missing the network is untrained and the agent should
    not be evaluated.
    """

    name = "DQN Card Counting"

    def __init__(self,
                 model_path: Optional[str] = None,
                 device=None,
                 unit: int = 50,
                 max_units: int = 50,
                 deviation_margin: float = 0.05):
        self.device = pick_device(device)
        self.unit = unit
        self.max_units = max_units
        # Minimum Q-value advantage the DQN must show for an alternative
        # action before we deviate from basic+I18. For Dueling QR-DQN the
        # Q-values represent expected return in normalized $50-units, so
        # 0.05 means "the deviation must be at least 5% of a unit bet
        # better in expected return". Lower this to express more
        # deviations, raise it to be more conservative.
        self.deviation_margin = deviation_margin
        self.loaded_from = None
        self.decision_count = 0
        self.deviation_count = 0

        if model_path and os.path.exists(model_path):
            self.net = load_dqn_net(model_path, device=self.device)
            self.loaded_from = model_path
        else:
            # No model: fall back to the new architecture with random weights
            # so the agent runs (and at margin>0 it will degrade to basic+I18).
            self.net = DuelingQRDQN().to(self.device)
        self.net.eval()
        self._q = NumpyQ(self.net)

    def get_bet(self, state) -> int:
        tc = state.get('pre_true_count', state['true_count'])
        return count_based_bet(tc, self.unit, self.max_units)

    def q_values(self, state) -> np.ndarray:
        """Mean Q-value per action for one state, shape (5,)."""
        return self._q(state_features_np(state))

    def get_action(self, state) -> int:
        self.decision_count += 1
        default = basic_strategy_with_deviations(state)
        valid = _valid_actions(state)

        q = self.q_values(state)
        masked = np.full(q.shape[0], -np.inf, dtype=np.float32)
        masked[valid] = q[valid]

        dqn_choice = int(np.argmax(masked))
        if dqn_choice == default:
            return default

        # The DQN disagrees. Only deviate if it is meaningfully more
        # confident than the default action.
        if masked[dqn_choice] - masked[default] >= self.deviation_margin:
            self.deviation_count += 1
            return dqn_choice
        return default


__all__ = [
    'FlatBetBasicStrategyAgent',
    'CountingBasicStrategyAgent',
    'DQNCardCountingAgent',
    'DQNNet',
    'DuelingQRDQN',
    'DuelingQNet',
    'load_dqn_net',
    'basic_strategy_action',
    'basic_strategy_with_deviations',
    'count_based_bet',
    'state_to_features',
    'state_features_np',
    'NumpyQ',
    'SURRENDER_INDICES',
    'pre_deal_bet_features',
    'pick_device',
    'HIT', 'STAND', 'DOUBLE', 'SPLIT', 'SURRENDER',
    'ILLUSTRIOUS_18',
    'FEATURE_CARD_VALUES',
    'INPUT_DIM',
    'BetValueNet',
    'BET_INPUT_DIM',
    'bet_features_from_composition',
    'load_bet_value_net',
    'composition_based_bet',
    'calibrate_quantile_ramp',
    'CompositionBettingAgent',
    'IntegratedCardCountingAgent',
]
