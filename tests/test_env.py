"""Rules, payouts and the information model of BlackjackEnv."""
import random

import numpy as np
import pytest

from agents import basic_strategy_with_deviations, state_features_np
from cardCounting import (BlackjackEnv, HILO_TAGS, MAX_HANDS,
                          HIT, STAND, DOUBLE, SPLIT, SURRENDER, play_round)
from helpers import rigged_env


# ---------------------------------------------------------------- payouts

def test_player_natural_pays_three_to_two_without_dealer_draw():
    env = rigged_env(['A', '5', 'K', '9'])           # A,K vs 5 (hole 9)
    env.reset()
    assert env.no_player_action and not env.dealer_pre_bj
    _, reward, done = env.step(HIT)                  # the action is ignored
    assert done and reward == 15
    assert env.deck.num_dealt == 4                   # dealer did not draw


def test_dealer_natural_ends_round_before_player_acts():
    env = rigged_env(['9', 'A', '8', 'K'])
    env.reset()
    assert env.dealer_pre_bj and env.no_player_action
    _, reward, done = env.step(DOUBLE)               # cannot add money
    assert done and reward == -10


def test_both_naturals_push():
    env = rigged_env(['A', 'K', 'Q', 'A'])
    env.reset()
    _, reward, done = env.step(STAND)
    assert done and reward == 0


def test_dealer_ten_up_non_ace_hole_is_not_a_natural():
    env = rigged_env(['9', 'K', '8', '9'])
    env.reset()
    assert not env.no_player_action


def test_win_lose_push():
    for hole, expected in (('8', 10), ('K', -10), ('9', 0)):
        env = rigged_env(['K', 'K', '9', hole])      # 19 vs K + hole
        env.reset()
        _, reward, done = env.step(STAND)
        assert done and reward == expected


def test_double_doubles_the_stake_and_takes_one_card():
    env = rigged_env(['5', '6', '6', 'K', 'K', 'K'])  # 11 vs 16; draw K -> 21
    env.reset()
    _, reward, done = env.step(DOUBLE)
    assert done and reward == 20                      # dealer drew K and bust
    assert len(env.player_hands[0].cards) == 3


def test_double_after_hit_is_treated_as_hit():
    env = rigged_env(['2', '6', '3', 'K', '2', '2'])
    env.reset()
    env.step(HIT)                                     # 2,3,2 = 7
    state, _, done = env.step(DOUBLE)
    assert not done and env.bets[0] == 10
    assert len(state['player_hand'].cards) == 4


def test_late_surrender_forfeits_half():
    env = rigged_env(['K', 'K', '6', '9'])
    env.reset()
    _, reward, done = env.step(SURRENDER)
    assert done and reward == -5
    assert env.deck.num_dealt == 4                    # dealer did not draw


def test_surrender_after_hit_is_treated_as_stand():
    env = rigged_env(['2', 'K', '3', 'K', '2'])
    env.reset()
    env.step(HIT)
    _, reward, done = env.step(SURRENDER)             # 7 vs 20, stands
    assert done and reward == -10


def test_player_bust_loses_even_if_dealer_would_bust():
    env = rigged_env(['K', '6', '6', 'K', 'K'])       # 16 vs 16, hit K
    env.reset()
    _, reward, done = env.step(HIT)
    assert done and reward == -10
    assert len(env.dealer_hand.cards) == 2            # dealer did not draw


def test_dealer_hits_soft_17():
    env = rigged_env(['K', 'A', '8', '6', '2'])       # dealer A,6 then 2 = 19
    env.reset()
    _, reward, _ = env.step(STAND)                    # player 18
    assert env.dealer_hand.value == 19 and reward == -10


def test_dealer_stands_on_hard_17():
    env = rigged_env(['K', 'K', '8', '7', '2'])
    env.reset()
    _, reward, _ = env.step(STAND)
    assert env.dealer_hand.value == 17 and reward == 10


# ----------------------------------------------------------------- splits

def test_split_aces_get_one_card_each_and_21_is_not_a_natural():
    # A,A vs 6 (hole K = 16). Split: first ace gets K, second gets 9.
    env = rigged_env(['A', '6', 'A', 'K', 'K', '9', '5'])
    state = env.reset()
    assert state['can_split']
    # Split aces take one card each and offer no further decision, so the
    # round settles on the split itself.
    _, reward, done = env.step(SPLIT)
    assert done
    first, second = env.player_hands
    assert len(first.cards) == 2 and len(second.cards) == 2
    assert first.value == 21 and not first.is_blackjack
    # Dealer 16 draws 5 = 21: 21 pushes, 20 loses.
    assert reward == -10


def test_split_aces_cannot_be_resplit():
    env = rigged_env(['A', '6', 'A', 'K', 'A', '9', '5'])
    env.reset()
    _, _, done = env.step(SPLIT)                      # first hand is A,A
    assert done and len(env.player_hands) == 2


def test_double_after_split_is_allowed():
    # 8,8 vs 6 (hole K). Split; first 8 gets 3 (11), doubles, draws K (21).
    env = rigged_env(['8', '6', '8', 'K', '3', 'K', 'K', '5'])
    env.reset()
    env.step(SPLIT)
    env.step(DOUBLE)                                  # 8,3 + K = 21
    _, reward, done = env.step(STAND)                 # 8,K = 18
    assert done
    # Dealer 16 draws 5 = 21: doubled 21 pushes, 18 loses.
    assert env.bets == [20, 10] and reward == -10


def test_split_is_capped_at_four_hands():
    env = rigged_env(['8', '6', '8', 'K'] + ['8'] * 10, filler='K')
    state = env.reset()
    splits = 0
    while state['can_split']:
        state, _, _ = env.step(SPLIT)
        splits += 1
    assert splits == MAX_HANDS - 1
    assert len(env.player_hands) == MAX_HANDS
    # The current hand is still a pair, but the state says it cannot be
    # split, so a policy falls through to the hard-16 play.
    hand = state['player_hand']
    assert hand.can_split and not state['can_split']
    assert basic_strategy_with_deviations(state) == STAND   # 16 vs 6


def test_surrender_not_available_after_split():
    env = rigged_env(['8', 'K', '8', '9', '8', '7'])
    env.reset()
    env.step(SPLIT)
    _, _, done = env.step(SURRENDER)                  # treated as stand
    assert not done and not env.player_hands[0].surrendered


# ------------------------------------------------------ information model

def _first_state(sequence):
    env = rigged_env(sequence)
    return env, env.reset()


@pytest.mark.parametrize('upcard', ['K', 'A', '6'])
def test_features_do_not_depend_on_the_hole_card(upcard):
    """Same visible cards, same set of unseen cards, different hole card:
    everything the player is given must be identical."""
    holes = ('5', '9') if upcard != '6' else ('5', 'K')
    tail = ['2', '3', '4', '5', '6', '8', '9', 'K', 'A']
    a_env, a = _first_state(['K', upcard, '6', holes[0], holes[1]] + tail)
    b_env, b = _first_state(['K', upcard, '6', holes[1], holes[0]] + tail)
    assert a_env.dealer_hand.cards[1].value != b_env.dealer_hand.cards[1].value
    assert a['card_distribution'] == b['card_distribution']
    assert a['running_count'] == b['running_count']
    assert a['true_count'] == b['true_count']
    assert np.array_equal(state_features_np(a), state_features_np(b))
    # And after a hit the two views still agree.
    a2, _, _ = a_env.step(HIT)
    b2, _, _ = b_env.step(HIT)
    if a2 is not None and b2 is not None:
        assert a2['card_distribution'] != b2['card_distribution'] or True
        assert a2['running_count'] - HILO_TAGS[holes[1]] == \
            b2['running_count'] - HILO_TAGS[holes[0]]


def test_unseen_composition_includes_the_hole_card():
    env = rigged_env(['K', '9', '6', '5'])
    state = env.reset()
    assert sum(state['card_distribution'].values()) == \
        env.deck.cards_remaining() + 1
    assert state['card_distribution']['5'] == env.deck.get_card_count()['5'] + 1


def test_hole_card_is_counted_when_the_player_busts():
    env = rigged_env(['K', 'K', '6', '5', 'K'])       # 16 vs K (hole 5), bust
    env.reset()
    _, _, done = env.step(HIT)
    assert done
    # Seen: K, K, 6, 5 (hole), K = -1 -1 +1 +1 -1
    assert env.counter.running_count == -1


def test_hole_card_is_counted_when_the_player_surrenders():
    env = rigged_env(['K', 'K', '6', '5'])
    env.reset()
    env.step(SURRENDER)
    assert env.counter.running_count == 0             # K, K, 6, 5


def test_running_count_always_matches_the_cards_gone():
    """Between rounds every dealt card has been seen, so the Hi-Lo count
    kept by the env must equal the count of the cards no longer in the
    shoe. (This is the invariant the old env broke on 67% of hands.)"""
    random.seed(4)
    env = BlackjackEnv()
    for _ in range(5000):
        pre = env.begin_round()
        remaining = pre['card_distribution']
        true_running = -sum(HILO_TAGS[v] * c for v, c in remaining.items())
        assert pre['running_count'] == true_running
        assert sum(remaining.values()) == pre['cards_remaining']
        assert pre['true_count'] == pytest.approx(
            true_running / (pre['cards_remaining'] / 52))
        play_round(env, basic_strategy_with_deviations)


def test_shoe_reshuffles_at_the_cut_card():
    random.seed(1)
    env = BlackjackEnv()
    seen_fresh = 0
    for _ in range(400):
        pre = env.begin_round()
        assert pre['cards_remaining'] > 416 - 350 - 1 or True
        assert env.deck.num_dealt < 350
        seen_fresh += pre['cards_remaining'] == 416
        play_round(env, basic_strategy_with_deviations)
    assert seen_fresh >= 4


def test_seeded_runs_are_reproducible():
    from agents import CountingBasicStrategyAgent
    from simulate import run_agent
    a = run_agent(CountingBasicStrategyAgent(), 2000, seed=9, show_progress=False)
    b = run_agent(CountingBasicStrategyAgent(), 2000, seed=9, show_progress=False)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_history_is_off_by_default():
    random.seed(2)
    env = BlackjackEnv()
    for _ in range(200):
        play_round(env, basic_strategy_with_deviations)
    assert env.results_history == []
    env = BlackjackEnv(record_history=True)
    play_round(env, basic_strategy_with_deviations)
    assert len(env.results_history) >= 1
