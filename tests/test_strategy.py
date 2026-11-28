"""Basic-strategy chart and Hi-Lo index plays."""
import random

import pytest

from agents import (basic_strategy_action, basic_strategy_with_deviations,
                    _valid_actions)
from cardCounting import (BlackjackEnv, HIT, STAND, DOUBLE, SPLIT, SURRENDER)
from helpers import make_state

BS = basic_strategy_action
IDX = basic_strategy_with_deviations


@pytest.mark.parametrize('cards,up,expected', [
    (['K', '6'], 10, SURRENDER),
    (['K', '6'], 9, SURRENDER),
    (['K', '5'], 10, SURRENDER),
    (['K', '7'], 11, SURRENDER),      # H17: 17 v A
    (['8', '8'], 11, SURRENDER),      # H17: 8,8 v A
    (['8', '8'], 10, SPLIT),
    (['K', '6'], 7, HIT),
    (['K', '6'], 6, STAND),
    (['K', '2'], 3, HIT),
    (['K', '2'], 4, STAND),
    (['6', '5'], 11, DOUBLE),         # H17: 11 v A
    (['6', '4'], 10, HIT),
    (['A', '7'], 2, DOUBLE),          # H17: soft 18 v 2
    (['A', '7'], 9, HIT),
    (['A', '8'], 6, DOUBLE),          # H17: soft 19 v 6
    (['A', 'A'], 10, SPLIT),
    (['K', 'K'], 6, STAND),
    (['5', '5'], 9, DOUBLE),
    (['4', '4'], 5, SPLIT),           # DAS
    (['9', '9'], 7, STAND),
])
def test_chart_cells(cards, up, expected):
    assert BS(make_state(cards, up)) == expected


@pytest.mark.parametrize('cards,up,expected', [
    # Soft 13-17 that can no longer double must HIT, never stand.
    (['A', '2', '3'], 5, HIT),        # soft 16
    (['A', '2', '4'], 4, HIT),        # soft 17
    (['A', '3', '3'], 6, HIT),        # soft 17
    (['A', '2', '2'], 6, HIT),        # soft 15
    # Soft 18 and 19 are "double, else stand".
    (['A', '3', '4'], 5, STAND),      # soft 18
    (['A', '4', '4'], 6, STAND),      # soft 19
    # Hard doubles fall back to hit.
    (['2', '3', '6'], 6, HIT),        # hard 11
])
def test_double_fallback_after_a_hit(cards, up, expected):
    state = make_state(cards, up)
    assert BS(state) == expected
    assert IDX(state) == expected


@pytest.mark.parametrize('cards,up,tc,expected', [
    # A play index must never replace a legal surrender.
    (['K', '6'], 10, 0.0, SURRENDER),
    (['K', '6'], 10, 3.0, SURRENDER),
    (['K', '5'], 10, 5.0, SURRENDER),
    (['K', '6'], 9, 6.0, SURRENDER),
    # Below its surrender index the hand is played instead.
    (['K', '6'], 10, -4.0, HIT),
    (['K', '5'], 10, -1.0, HIT),
    (['K', '6'], 9, -1.0, HIT),
    # Fab 4.
    (['K', '4'], 10, 3.0, SURRENDER),
    (['K', '4'], 10, 2.0, HIT),
    (['K', '5'], 9, 2.0, SURRENDER),
    (['K', '5'], 9, 1.0, HIT),
    (['K', '5'], 11, -2.0, HIT),
    (['7', '7'], 10, 3.0, SURRENDER),  # a pair that is not being split
    (['8', '8'], 10, 3.0, SPLIT),      # ... but a split is not overridden
    (['8', '8'], 11, -5.0, SURRENDER),
])
def test_surrender_and_play_indices_are_separate(cards, up, tc, expected):
    assert IDX(make_state(cards, up, true_count=tc)) == expected


@pytest.mark.parametrize('cards,up,tc,expected', [
    # With surrender unavailable (3 cards) the play indices apply.
    (['K', '4', '2'], 10, 0.0, STAND),
    (['K', '4', '2'], 10, -0.5, HIT),
    (['K', '3', '2'], 10, 4.0, STAND),
    (['K', '3', '2'], 10, 3.0, HIT),
    (['K', '2'], 3, 2.0, STAND),
    (['K', '2'], 3, 1.0, HIT),
    (['6', '4'], 10, 4.0, DOUBLE),
    (['5', '4'], 2, 1.0, DOUBLE),
    (['K', 'K'], 6, 4.0, SPLIT),
    # Deep-negative hit indices: not triggered at moderately negative counts.
    (['K', '4'], 5, -3.0, STAND),
    (['K', '4'], 6, -3.0, STAND),
    (['K', '4'], 4, -2.0, STAND),
    (['K', '4'], 4, -6.0, HIT),
])
def test_play_indices(cards, up, tc, expected):
    assert IDX(make_state(cards, up, true_count=tc)) == expected


def test_surrender_not_offered_on_split_hands():
    state = make_state(['K', '6'], 10, true_count=2.0, splitted=True)
    assert IDX(state) == STAND
    assert BS(state) == HIT


def test_policies_only_emit_legal_actions():
    random.seed(3)
    env = BlackjackEnv()
    decisions = 0
    for _ in range(6000):
        env.begin_round()
        state = env.reset()
        if env.no_player_action:
            env.step(STAND)
            continue
        done = False
        while not done:
            valid = _valid_actions(state)
            for policy in (BS, IDX):
                assert policy(state) in valid, (policy.__name__, state)
            decisions += 1
            state, _, done = env.step(IDX(state))
    assert decisions > 6000
