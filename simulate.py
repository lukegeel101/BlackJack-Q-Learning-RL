"""Run the blackjack agents and summarize them side by side.

Every agent is run with the SAME seed. The shoe is the only consumer of
`random`, so each agent faces the identical sequence of shuffled shoes and
the runs differ only where the agents' own decisions change how many cards a
round uses.

Run directly:

    python simulate.py                     # quick: 50k hands per agent
    python simulate.py --hands 200000 --seed 42
    python simulate.py --no-plot

For conclusions use compare_integrated.py, which repeats this over many
seeds and reports paired confidence intervals. One seed is not evidence.
"""

import argparse
import os
import random
import time
from typing import Sequence

import numpy as np

from cardCounting import BlackjackEnv, play_round
from agents import (
    FlatBetBasicStrategyAgent,
    CountingBasicStrategyAgent,
    DQNCardCountingAgent,
    IntegratedCardCountingAgent,
)


def run_agent(agent,
              num_hands: int,
              num_decks: int = 8,
              seed: int = None,
              show_progress: bool = True):
    """Play `num_hands` hands with `agent` on a fresh env.

    Returns (rewards, bets, true_counts) as numpy arrays of length num_hands.
    `bets` is the initial wager per round; `true_counts` is the pre-deal
    Hi-Lo true count the bet was placed on.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    env = BlackjackEnv(num_decks=num_decks)

    rewards = np.zeros(num_hands, dtype=np.float64)
    bets = np.zeros(num_hands, dtype=np.float64)
    true_counts = np.zeros(num_hands, dtype=np.float64)

    iterator = range(num_hands)
    if show_progress:
        try:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc=agent.name, leave=False)
        except ImportError:
            pass

    for i in iterator:
        # The bet is placed on pre-deal information only.
        pre = env.begin_round()
        bet = int(agent.get_bet(pre))
        rewards[i] = play_round(env, agent.get_action, bet)
        bets[i] = bet
        true_counts[i] = pre['true_count']

    return rewards, bets, true_counts


def edge_pct(rewards: np.ndarray, bets: np.ndarray) -> float:
    """Profit per dollar of initial wager, in percent. The denominator is the
    money actually bet, not hands x unit: dividing by flat-bet volume
    inflates any agent that ramps its bets."""
    wagered = float(bets.sum())
    return float(rewards.sum()) / wagered * 100.0 if wagered > 0 else 0.0


def summarize(name: str,
              rewards: np.ndarray,
              bets: np.ndarray) -> dict:
    """Print and return summary stats for an agent."""
    total_profit = float(rewards.sum())
    total_wagered = float(bets.sum())
    avg_bet = float(bets.mean())
    avg_profit = float(rewards.mean())
    edge = edge_pct(rewards, bets)
    win_rate = float((rewards > 0).mean()) * 100.0
    loss_rate = float((rewards < 0).mean()) * 100.0
    push_rate = float((rewards == 0).mean()) * 100.0

    print(f"  {name}")
    print(f"    hands           : {len(rewards):,}")
    print(f"    avg bet         : ${avg_bet:,.2f}")
    print(f"    total wagered   : ${total_wagered:,.0f}")
    print(f"    net profit      : ${total_profit:+,.2f}")
    print(f"    profit / hand   : ${avg_profit:+.4f}")
    print(f"    edge (per $1)   : {edge:+.3f}%")
    print(f"    win/loss/push   : {win_rate:.2f}% / {loss_rate:.2f}% / {push_rate:.2f}%")

    return {
        'name': name,
        'hands': len(rewards),
        'total_profit': total_profit,
        'total_wagered': total_wagered,
        'avg_bet': avg_bet,
        'edge_pct': edge,
        'win_rate_pct': win_rate,
    }


def build_agents(unit=50, max_units=50, rl_model='dqn_agent.pt',
                 bet_model='bet_value_net.pt',
                 play_model='dqn_agent_distilled.pt', margin=0.05):
    """The four agents, skipping any whose model files are missing."""
    agents = [
        FlatBetBasicStrategyAgent(flat_bet=unit),
        CountingBasicStrategyAgent(unit=unit, max_units=max_units),
    ]
    if rl_model and os.path.exists(rl_model):
        agents.append(DQNCardCountingAgent(
            model_path=rl_model, unit=unit, max_units=max_units))
    if (bet_model and play_model and os.path.exists(bet_model)
            and os.path.exists(play_model)):
        agents.append(IntegratedCardCountingAgent(
            bet_model_path=bet_model, play_model_path=play_model,
            unit=unit, max_units=max_units, deviation_margin=margin))
    return agents


def plot_cumulative(results: Sequence[tuple], save_path: str = None):
    """results: sequence of (name, rewards_array). Plots cumulative profit."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipping plot")
        return

    fig, ax = plt.subplots(figsize=(11, 6))
    for name, rewards in results:
        ax.plot(np.cumsum(rewards), label=name, linewidth=1.2)
    ax.axhline(0, color='black', linestyle='--', linewidth=0.6, alpha=0.6)
    ax.set_xlabel('Hand number')
    ax.set_ylabel('Cumulative profit ($)')
    ax.set_title('Blackjack agent comparison: cumulative profit')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=120)
        print(f"saved plot -> {save_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hands', type=int, default=50_000,
                        help='hands to play per agent (default 50,000)')
    parser.add_argument('--seed', type=int, default=None,
                        help='shared by every agent')
    parser.add_argument('--model', type=str, default='dqn_agent.pt',
                        help='RL weights for Agent 3')
    parser.add_argument('--bet-model', default='bet_value_net.pt')
    parser.add_argument('--play-model', default='dqn_agent_distilled.pt')
    parser.add_argument('--unit', type=int, default=50,
                        help='betting unit (default 50)')
    parser.add_argument('--max-units', type=int, default=50,
                        help='max bet in units (default 50 = $2500)')
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--plot-path', default='comparison.png')
    args = parser.parse_args()

    agents = build_agents(args.unit, args.max_units, args.model,
                          args.bet_model, args.play_model)
    seed = args.seed if args.seed is not None else random.randrange(2**31)
    print(f"Running {len(agents)} agent(s) for {args.hands:,} hands each "
          f"on shared seed {seed}.\n")

    raw_results = []
    summaries = []
    for agent in agents:
        t0 = time.time()
        rewards, bets, _ = run_agent(agent, args.hands, seed=seed)
        print(f"\n[{time.time() - t0:.1f}s] {agent.name}:")
        summaries.append(summarize(agent.name, rewards, bets))
        raw_results.append((agent.name, rewards))

    print("\n--- net profit, highest first (one seed; not a ranking) ---")
    for s in sorted(summaries, key=lambda s: s['total_profit'], reverse=True):
        print(f"  ${s['total_profit']:+,.2f}   {s['name']}")

    if not args.no_plot:
        plot_cumulative(raw_results, save_path=args.plot_path)


if __name__ == '__main__':
    main()
