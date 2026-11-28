"""Shipped checkpoints, feature spec and the agents built on them."""
import os
import random

import numpy as np
import pytest
import torch

from agents import (BET_INPUT_DIM, INPUT_DIM, BetValueNet, DuelingQNet,
                    DuelingQRDQN, DQNNet, NumpyQ, CountingBasicStrategyAgent,
                    load_bet_value_net, load_dqn_net, state_features_np,
                    state_to_features)
from cardCounting import BlackjackEnv, HIT, STAND
from helpers import rigged_env
from simulate import build_agents, edge_pct, run_agent

PLAY_MODELS = ('dqn_agent.pt', 'dqn_agent_distilled.pt')
LADDER = {50 * u for u in (1, 2, 4, 8, 16, 24, 32, 40, 50)}


def test_scripts_import():
    import compare_integrated, score_play, score_bet                 # noqa: F401
    import train_dqn, train_supervised, gen_optimal_dataset          # noqa: F401
    import gen_bet_dataset, train_bet_value, calibrate_bet_ramp      # noqa: F401
    import mc_true_ev, make_video                                    # noqa: F401


def test_feature_dims():
    assert INPUT_DIM == 34 and BET_INPUT_DIM == 15
    for net in (DuelingQRDQN, DuelingQNet, DQNNet):
        assert net.INPUT_DIM == INPUT_DIM
    assert BetValueNet.INPUT_DIM == BET_INPUT_DIM
    env = BlackjackEnv()
    feats = state_features_np(env.reset())
    assert feats.shape == (INPUT_DIM,) and feats.dtype == np.float32
    assert np.isfinite(feats).all()
    # The 13 ratio features are a probability distribution over ranks.
    assert feats[21:].sum() == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize('cls', [DQNNet, DuelingQNet, DuelingQRDQN])
def test_numpy_inference_matches_torch(cls):
    torch.manual_seed(0)
    net = cls()
    net.eval()
    fast = NumpyQ(net)
    random.seed(0)
    env = BlackjackEnv()
    for _ in range(20):
        state = env.reset()
        with torch.no_grad():
            want = net.q_values(state_to_features(state)).squeeze(0).numpy()
        assert np.allclose(fast(state_features_np(state)), want, atol=1e-5)
        env.step(STAND)


@pytest.mark.parametrize('path', PLAY_MODELS)
def test_play_checkpoints_load(path):
    if not os.path.exists(path):
        pytest.skip(f'{path} not present')
    net = load_dqn_net(path)
    with torch.no_grad():
        q = net.q_values(torch.zeros(1, INPUT_DIM))
    assert tuple(q.shape) == (1, 5) and torch.isfinite(q).all()


def test_bet_checkpoint_has_a_quantile_ramp_on_the_hilo_ladder():
    if not os.path.exists('bet_value_net.pt'):
        pytest.skip('bet_value_net.pt not present')
    net, ramp = load_bet_value_net('bet_value_net.pt')
    assert 'ev_edges' in ramp, 'run calibrate_bet_ramp.py'
    assert {50 * u for u in ramp['ev_units']} <= LADDER
    with torch.no_grad():
        assert torch.isfinite(net(torch.zeros(1, BET_INPUT_DIM))).all()


def test_agents_play_and_bet_within_limits():
    for agent in build_agents():
        rewards, bets, _ = run_agent(agent, 3000, seed=123, show_progress=False)
        assert np.isfinite(rewards).all(), agent.name
        assert set(np.unique(bets)) <= LADDER, agent.name
        assert -15.0 < edge_pct(rewards, bets) < 15.0, agent.name


def test_integrated_agent_is_risk_matched_to_the_counter():
    """The quantile ramp must reproduce the Hi-Lo bet distribution. If the
    env's counting or the betting net changes, the ramp has to be
    recalibrated, and this is the check that notices."""
    agents = {a.name: a for a in build_agents()}
    integrated = next((a for n, a in agents.items() if n.startswith('Integrated')), None)
    if integrated is None:
        pytest.skip('integrated agent models not present')
    _, counter_bets, _ = run_agent(CountingBasicStrategyAgent(), 40000, seed=5,
                                   show_progress=False)
    _, bets, _ = run_agent(integrated, 40000, seed=5, show_progress=False)
    assert bets.mean() == pytest.approx(counter_bets.mean(), rel=0.03)


@pytest.mark.parametrize('upcard,holes', [('K', ('5', '9')), ('A', ('5', '9')),
                                          ('6', ('5', 'K'))])
def test_no_agent_can_read_the_hole_card(upcard, holes):
    """Regression test for the hole-card leak: with the same visible cards
    and the same unseen cards, an agent must act identically whichever of
    two cards is face down."""
    tail = ['2', '3', '4', '5', '6', '8', '9', 'K', 'A']
    for player in (['K', '6'], ['9', '3'], ['K', '8'], ['A', '6']):
        seq_a = [player[0], upcard, player[1], holes[0], holes[1]] + tail
        seq_b = [player[0], upcard, player[1], holes[1], holes[0]] + tail
        env_a, env_b = rigged_env(seq_a), rigged_env(seq_b)
        state_a, state_b = env_a.reset(), env_b.reset()
        for agent in build_agents():
            assert agent.get_action(state_a) == agent.get_action(state_b), agent.name
            if hasattr(agent, 'q_values'):
                assert np.array_equal(agent.q_values(state_a),
                                      agent.q_values(state_b)), agent.name
