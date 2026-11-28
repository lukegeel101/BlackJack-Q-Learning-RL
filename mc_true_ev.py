"""Monte-Carlo cross-check of the exact round EV.

exact_ev.round_ev and the simulator are independent implementations of the
same game. This replays a sample of benchmark compositions many times in the
simulator and compares the average result with the exact figure.

The two are not expected to be identical: the simulation plays basic
strategy + index plays and allows re-splitting, while the exact figure is
optimal play without re-splits. Those two differences are small and partly
cancel, so the check is that the standardized differences look like noise
around a small offset, and that the two agree in how compositions rank.

Run:
    python mc_true_ev.py --bench bet_bench.npz --num-comps 150 --reps 20000
"""
import argparse
import multiprocessing as mp
import random
import time

import numpy as np

_TEN_RANKS = ('2', '3', '4', '5', '6', '7', '8', '9', '10', 'A')


def _worker(args):
    comps, reps, seed = args
    from cardCounting import BlackjackEnv, Card, HILO_TAGS, play_round
    from agents import basic_strategy_with_deviations
    random.seed(seed)
    env = BlackjackEnv(num_decks=8)
    means = np.zeros(len(comps))
    sems = np.zeros(len(comps))
    for i, comp in enumerate(comps):
        cards = [Card('S', v) for v, c in zip(_TEN_RANKS, comp) for _ in range(int(c))]
        running = -sum(HILO_TAGS[c.value] for c in cards)
        total = total_sq = 0.0
        for _ in range(reps):
            random.shuffle(cards)
            env.deck.set_cards(cards)
            env.counter.running_count = running
            env.begin_round()
            r = play_round(env, basic_strategy_with_deviations)
            total += r
            total_sq += r * r
        means[i] = total / reps
        sems[i] = np.sqrt(max(total_sq / reps - means[i] ** 2, 0.0) / reps)
    return means, sems


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bench', default='bet_bench.npz')
    p.add_argument('--num-comps', type=int, default=150)
    p.add_argument('--reps', type=int, default=20000)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=2024)
    a = p.parse_args()

    d = np.load(a.bench)
    rng = np.random.default_rng(a.seed)
    pick = rng.choice(len(d['true_ev']), size=min(a.num_comps, len(d['true_ev'])),
                      replace=False)
    comps = d['comp10'][pick].astype(int)
    exact = d['true_ev'][pick].astype(np.float64)

    print(f"Replaying {len(comps)} compositions x {a.reps:,} rounds "
          f"({len(comps) * a.reps / 1e6:.1f}M rounds)...")
    t0 = time.time()
    chunks = np.array_split(np.arange(len(comps)), a.workers)
    jobs = [(comps[idx], a.reps, a.seed + 100 * w) for w, idx in enumerate(chunks)]
    if a.workers > 1:
        with mp.get_context('spawn').Pool(a.workers) as pool:
            res = pool.map(_worker, jobs)
    else:
        res = [_worker(jobs[0])]
    mc = np.concatenate([r[0] for r in res])
    sem = np.concatenate([r[1] for r in res])
    print(f"done in {(time.time() - t0) / 60:.1f} min\n")

    diff = mc - exact
    z = (diff - diff.mean()) / sem
    print(f"  mean(simulated - exact)   {diff.mean() * 100:+.3f}%  "
          f"(SE {sem.mean() / np.sqrt(len(sem)) * 100:.3f}%)")
    print(f"  sd of standardized diffs  {z.std(ddof=1):.3f}   (1.0 = pure MC noise)")
    print(f"  corr(simulated, exact)    {np.corrcoef(mc, exact)[0, 1]:.4f}")
    ceiling = np.sqrt(exact.var() / (exact.var() + (sem ** 2).mean()))
    print(f"  expected corr if the two agree, given MC noise: {ceiling:.4f}")


if __name__ == '__main__':
    main()
