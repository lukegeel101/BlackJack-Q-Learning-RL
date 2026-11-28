"""Score play policies against exact solver EVs (gen_optimal_dataset.py).

Every decision state in the dataset carries the exact EV of each legal
action, so a policy's quality is measured without any money variance:

  * EV-loss  = EV(optimal action) - EV(chosen action), averaged over states.
               Zero is perfect play.
  * agree    = share of states where the chosen action is optimal.

Policies scored:
  * basic strategy alone
  * basic strategy + Hi-Lo index plays (what Agents 2-4 fall back to)
  * each network as a hybrid: index play unless the net prefers another legal
    action by at least `margin` (this is how Agents 3 and 4 use a net)
  * each network on its own (argmax)

The strategy tables are re-evaluated from the stored hands, so the scores
always reflect the current tables in agents.py.

Run:
    python score_play.py --dataset optimal_dataset_heldout.npz \
        --models dqn_agent_distilled.pt dqn_agent.pt
"""
import argparse
from collections import defaultdict

import numpy as np
import torch

from agents import (basic_strategy_action, basic_strategy_with_deviations,
                    load_dqn_net)
from cardCounting import Card, Hand, RANKS

ACTION_NAME = ['HIT', 'STAND', 'DOUBLE', 'SPLIT', 'SURR']


def rebuild_states(d):
    """Decision states (without a composition) from the stored hands."""
    states = []
    for i in range(len(d['optimal'])):
        hand = Hand()
        hand.is_splitted = bool(d['splitted'][i])
        for idx in d['cards'][i]:
            if idx < 0:
                break
            hand.add_card(Card('S', RANKS[idx]))
        states.append({
            'dealer_up_card': int(d['upcard'][i]),
            'player_hand': hand,
            'player_value': hand.value,
            'is_soft': hand.is_soft,
            'can_split': bool(d['can_split'][i]),
            'true_count': float(d['true_count'][i]),
        })
    return states


def hybrid_actions(q, mask, default, margin):
    qm = np.where(mask, q, -np.inf)
    choice = qm.argmax(axis=1)
    rows = np.arange(len(q))
    override = (choice != default) & (qm[rows, choice] - qm[rows, default] >= margin)
    return np.where(override, choice, default), override


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='optimal_dataset_heldout.npz')
    p.add_argument('--models', nargs='*', default=[])
    p.add_argument('--margins', type=float, nargs='+', default=[0.05])
    p.add_argument('--cells', type=int, default=0,
                   help='also list the N costliest cells of the index policy')
    p.add_argument('--boot', type=int, default=2000)
    a = p.parse_args()

    d = np.load(a.dataset)
    evs, mask, opt = d['ev_actions'], d['valid_mask'], d['optimal']
    n = len(opt)
    rows = np.arange(n)
    best = np.where(mask, evs, -np.inf).max(axis=1)
    states = rebuild_states(d)
    chart = np.array([basic_strategy_action(s) for s in states])
    index = np.array([basic_strategy_with_deviations(s) for s in states])
    for name, acts in (('chart', chart), ('index', index)):
        assert mask[rows, acts].all(), f"{name} policy chose an illegal action"

    def loss_of(actions):
        return best - evs[rows, actions]

    rng = np.random.default_rng(0)
    boot_idx = rng.integers(0, n, (a.boot, n))
    base_loss = loss_of(index)

    def report(label, actions, override=None):
        loss = loss_of(actions)
        line = (f"{label:<40}{loss.mean():>10.5f}"
                f"{(actions == opt).mean() * 100:>9.2f}%")
        if label != 'basic + index plays':
            diff = base_loss - loss
            bs = diff[boot_idx].mean(axis=1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            line += f"   {diff.mean():+.5f} [{lo:+.5f}, {hi:+.5f}]"
        print(line)
        if override is not None and override.any():
            o = override
            print(f"{'':4}overrides {o.mean() * 100:.2f}% of states; there the "
                  f"index play was optimal {(index[o] == opt[o]).mean() * 100:.0f}%"
                  f" of the time, the net {(actions[o] == opt[o]).mean() * 100:.0f}%"
                  f"; EV-loss {base_loss[o].mean():.4f} -> {loss[o].mean():.4f}")

    print(f"{n:,} decision states from {a.dataset}\n")
    print(f"{'policy':<40}{'EV-loss':>10}{'agree':>10}"
          f"   gain over index play [95% CI]")
    report('basic strategy', chart)
    report('basic + index plays', index)

    feats = torch.from_numpy(d['features'])
    for path in a.models:
        net = load_dqn_net(path)
        net.eval()
        with torch.no_grad():
            q = net.q_values(feats).numpy()
        name = path.split('/')[-1]
        for margin in a.margins:
            acts, override = hybrid_actions(q, mask, index, margin)
            report(f"{name} hybrid @{margin}", acts, override)
        report(f"{name} alone", np.where(mask, q, -np.inf).argmax(axis=1))

    if a.cells:
        cells = defaultdict(lambda: [0, 0.0, 0])
        for i in np.where(base_loss > 1e-9)[0]:
            s = states[i]
            kind = ('pair' if s['can_split'] and len(s['player_hand'].cards) == 2
                    else 'soft' if s['is_soft'] else 'hard')
            key = (kind, s['player_value'], s['dealer_up_card'],
                   min(len(s['player_hand'].cards), 3),
                   ACTION_NAME[index[i]], ACTION_NAME[opt[i]])
            cells[key][0] += 1
            cells[key][1] += base_loss[i]
        print(f"\nCostliest cells of the index policy "
              f"(kind, total, upcard, cards(3=3+), played -> optimal):")
        total = base_loss.sum()
        for key, (cnt, lost, _) in sorted(cells.items(),
                                          key=lambda kv: -kv[1][1])[:a.cells]:
            print(f"  {str(key):<52} n={cnt:<5} share of loss "
                  f"{lost / total * 100:5.1f}%  mean {lost / cnt:.4f}")


if __name__ == '__main__':
    main()
