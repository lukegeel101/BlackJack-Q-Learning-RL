"""Head-to-head comparison of all four agents over many seeds.

All agents run on the SAME seeds (common random numbers): each faces the
identical sequence of shuffled shoes, and differs only where its own
decisions change how many cards a round uses. Differences between agents are
therefore reported PAIRED by seed.

Agents compared:
  1. Flat-bet basic strategy            (baseline house edge)
  2. Hi-Lo counter: basic + index play, Hi-Lo bet ramp
  3. RL DQN card counting
  4. Integrated: composition bet + solver-distilled play

Run:
    python compare_integrated.py --hands 100000 --seeds $(seq 1 24) --workers 6
"""
import argparse
import json
import multiprocessing as mp

import numpy as np


def t_critical(df: int) -> float:
    """Two-sided 95% Student-t critical value (Cornish-Fisher expansion;
    within 0.001 of the exact value for df >= 5)."""
    z = 1.959964
    g1 = (z ** 3 + z) / 4
    g2 = (5 * z ** 5 + 16 * z ** 3 + 3 * z) / 96
    g3 = (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / 384
    return z + g1 / df + g2 / df ** 2 + g3 / df ** 3


def paired_ci(diffs):
    """Mean and 95% t half-width of per-seed differences."""
    d = np.asarray(diffs, dtype=np.float64)
    if len(d) < 2:
        return float(d.mean()), float('nan')
    se = d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(t_critical(len(d) - 1) * se)


def _run_seed(job):
    seed, hands, cfg = job
    import torch
    torch.set_num_threads(1)
    from simulate import build_agents, run_agent, edge_pct
    out = {'seed': seed}
    for ag in build_agents(**cfg):
        r, b, tc = run_agent(ag, hands, seed=seed, show_progress=False)
        decisions = getattr(ag, 'decision_count', 0)
        out[ag.name] = {
            'edge': edge_pct(r, b),
            'per_hand': float(r.mean()),
            'avg_bet': float(b.mean()),
            'profit': float(r.sum()),
            'sd_per_hand': float(r.std()),
            'mean_tc': float(tc.mean()),
            'override_pct': (getattr(ag, 'deviation_count', 0)
                             / decisions * 100 if decisions else 0.0),
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--hands', type=int, default=100000)
    p.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5, 6])
    p.add_argument('--bet-model', default='bet_value_net.pt')
    p.add_argument('--play-model', default='dqn_agent_distilled.pt')
    p.add_argument('--rl-model', default='dqn_agent.pt')
    p.add_argument('--unit', type=int, default=50)
    p.add_argument('--max-units', type=int, default=50)
    p.add_argument('--margin', type=float, default=0.05)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--json', default=None, help='also write raw results here')
    a = p.parse_args()

    cfg = dict(unit=a.unit, max_units=a.max_units, rl_model=a.rl_model,
               bet_model=a.bet_model, play_model=a.play_model, margin=a.margin)
    jobs = [(s, a.hands, cfg) for s in a.seeds]
    print(f"{len(a.seeds)} seeds x {a.hands:,} hands per agent "
          f"(common random numbers)\n")

    if a.workers > 1:
        with mp.get_context('spawn').Pool(a.workers) as pool:
            results = pool.map(_run_seed, jobs)
    else:
        results = [_run_seed(j) for j in jobs]
    results.sort(key=lambda r: r['seed'])
    names = [k for k in results[0] if k != 'seed']

    for r in results:
        print(f"  seed {r['seed']}: " + "  ".join(
            f"{n.split()[0]} {r[n]['edge']:+.2f}%" for n in names))

    def col(name, key):
        return np.array([r[name][key] for r in results])

    print(f"\n{'agent':<46}{'edge':>9}{'$/hand':>10}{'avg bet':>10}"
          f"{'SD/hand':>10}{'override':>10}")
    for n in names:
        print(f"{n:<46}{col(n, 'edge').mean():>+8.3f}%"
              f"{col(n, 'per_hand').mean():>+10.4f}"
              f"{col(n, 'avg_bet').mean():>10.1f}"
              f"{col(n, 'sd_per_hand').mean():>10.1f}"
              f"{col(n, 'override_pct').mean():>9.2f}%")

    counter = names[1]
    print(f"\nPaired by seed against the Hi-Lo counter "
          f"(mean, 95% t interval, n={len(results)}):")
    for n in names[2:]:
        m, h = paired_ci(col(n, 'edge') - col(counter, 'edge'))
        m2, h2 = paired_ci(col(n, 'per_hand') - col(counter, 'per_hand'))
        wins = int((col(n, 'per_hand') > col(counter, 'per_hand')).sum())
        print(f"  {n}")
        print(f"    edge   {m:+.3f}%  [{m - h:+.3f}, {m + h:+.3f}]")
        print(f"    $/hand {m2:+.4f}  [{m2 - h2:+.4f}, {m2 + h2:+.4f}]   "
              f"ahead on {wins} of {len(results)} seeds")

    if a.json:
        with open(a.json, 'w') as fh:
            json.dump({'hands': a.hands, 'results': results}, fh, indent=1)
        print(f"\nraw results -> {a.json}")


if __name__ == '__main__':
    main()
