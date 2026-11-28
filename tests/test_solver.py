"""The exact solvers: reference (optimal_policy) and compiled (exact_ev)."""
import math
import random

import pytest

import optimal_policy as op
from agents import _valid_actions, basic_strategy_with_deviations
from cardCounting import BlackjackEnv, HIT, STAND, DOUBLE, SPLIT, SURRENDER

FRESH = (32,) * 8 + (128, 32)
R = op.RANK_TO_IDX


def _evs(cards, up, comp=FRESH, splitted=False):
    """Reference-solver EVs for a starting hand off the top of `comp`."""
    comp = list(comp)
    comp[R[up]] -= 1
    value, soft = 0, 0
    for c in cards:
        comp[R[c]] -= 1
        value, soft = op.apply_card(value, soft, R[c])
    pair = len(cards) == 2 and cards[0] == cards[1]
    return op.evaluate_actions(
        player_value=value, soft_aces=soft, num_cards=len(cards),
        is_blackjack=False, can_split=pair,
        pair_rank_idx=R[cards[0]] if pair else -1, is_splitted=splitted,
        is_split_aces=False, can_surrender=not splitted,
        upcard_rank_idx=R[up], comp=tuple(comp))


@pytest.mark.parametrize('cards,up,expected', [
    (['T', '6'], 'T', SURRENDER),
    (['T', '6'], '7', HIT),
    (['T', '6'], '6', STAND),
    (['6', '5'], '6', DOUBLE),
    (['T', 'T'], '6', STAND),
    (['8', '8'], '6', SPLIT),
    (['A', 'A'], 'T', SPLIT),
    (['T', '2'], '2', HIT),
    (['T', '2'], '4', STAND),
    (['A', '7'], '9', HIT),
    (['A', '6'], '5', DOUBLE),
    (['T', '7'], 'A', SURRENDER),          # H17
])
def test_reference_solver_reproduces_basic_strategy_on_a_fresh_shoe(cards, up, expected):
    evs = _evs(cards, up)
    assert max(evs, key=evs.get) == expected


def test_solver_does_not_know_the_hole_card():
    """The dealer distribution is a function of the unseen composition only,
    and after a peek it excludes exactly the rank that makes a natural."""
    comp = list(FRESH)
    comp[R['T']] -= 1
    dist = dict(op.dealer_outcome_dist(R['T'], tuple(comp)))
    assert sum(dist.values()) == pytest.approx(1.0)
    # Ten up, no ace in the hole. A hole ten gives 20 outright; other
    # routes to 20 add to it. 21 is only reachable by drawing, so it is far
    # rarer than the 7.7% chance an unrestricted hole card would be an ace.
    non_ace = sum(comp) - comp[R['A']]
    assert dist[20] > comp[R['T']] / non_ace
    assert 0 < dist[21] < 0.05
    comp_ace = list(FRESH)
    comp_ace[R['A']] -= 1
    dist = dict(op.dealer_outcome_dist(R['A'], tuple(comp_ace)))
    assert sum(dist.values()) == pytest.approx(1.0)


def test_solver_on_live_states_is_finite_and_legal():
    random.seed(8)
    env = BlackjackEnv()
    checked = 0
    while checked < 15:
        env.begin_round()
        state = env.reset()
        if env.no_player_action:
            env.step(STAND)
            continue
        done = False
        while not done and checked < 15:
            evs, best = op.evaluate_state(state)
            valid = _valid_actions(state)
            assert best in valid
            assert set(evs) == set(valid)
            for a in valid:
                assert math.isfinite(evs[a]) and -2.0 <= evs[a] <= 2.0
            checked += 1
            state, _, done = env.step(basic_strategy_with_deviations(state))
    op.clear_caches()


# ------------------------------------------------------------ compiled solver

exact_ev = pytest.importorskip('exact_ev')


def test_exact_round_ev_of_a_fresh_shoe():
    ev = exact_ev.round_ev(FRESH)
    # 8 decks, H17, DAS, late surrender, no re-split: about -0.6%.
    assert ev == pytest.approx(-0.00607, abs=2e-4)


def test_exact_ev_accepts_env_compositions():
    env = BlackjackEnv()
    pre = env.begin_round()
    assert exact_ev.round_ev(pre['card_distribution']) == \
        pytest.approx(exact_ev.round_ev(FRESH))


@pytest.mark.parametrize('comp', [
    FRESH,
    (30, 28, 31, 25, 27, 30, 29, 31, 96, 20),      # ten- and ace-poor
    (10, 12, 9, 8, 11, 14, 13, 12, 70, 22),        # deep, ten- and ace-rich
])
def test_compiled_solver_matches_the_reference_cell_by_cell(comp):
    _, cells = exact_ev.round_ev_cells(comp)
    hands = [('T', '6', 'T'), ('5', '6', '6'), ('8', '8', 'A'), ('A', 'A', '6'),
             ('A', '7', '3'), ('9', '9', '7'), ('T', 'T', '5'), ('2', '2', '8')]
    for a, b, up in hands:
        evs = _evs([a, b], up, comp)
        lo, hi = sorted((R[a], R[b]))
        assert cells[R[up], lo, hi] == pytest.approx(max(evs.values()), abs=1e-10)
    op.clear_caches()


def test_richer_shoe_has_higher_ev():
    rich = (20, 20, 20, 20, 20, 32, 32, 32, 128, 32)     # low cards removed
    poor = (32, 32, 32, 32, 32, 32, 32, 32, 88, 22)      # tens and aces removed
    assert exact_ev.round_ev(rich) > exact_ev.round_ev(FRESH) > exact_ev.round_ev(poor)
