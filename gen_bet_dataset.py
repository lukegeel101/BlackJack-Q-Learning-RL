"""Build an exact-EV dataset for the composition-aware BETTING model.

Samples pre-deal shoe compositions from natural play (flat bet, basic
strategy + index plays) and labels each one with the exact optimal-play EV of
the next round (exact_ev.round_ev). Per composition it stores:

  * bet_features : 13 rank fractions + penetration + fraction remaining,
                   what a bettor knows when the bet is placed
  * true_count   : the pre-deal Hi-Lo true count (the classic signal)
  * true_ev      : exact EV of the next round, per unit bet
  * comp10       : the 10-rank composition the label was computed from

The labels are exact, so a few thousand compositions carry more information
than millions of realized hand outcomes (one outcome has a standard deviation
near 1.15 bets; the EV being predicted varies by about 0.02).

Run:
    python gen_bet_dataset.py --num-comps 12000 --seed 1 --out bet_train.npz
    python gen_bet_dataset.py --num-comps 3000 --seed 999 --out bet_bench.npz
"""
import argparse
import multiprocessing as mp
import random
import time

import numpy as np


def sample_compositions(n, gap, seed, num_decks=8):
    """n pre-deal snapshots, one every `gap` hands of natural play."""
    from cardCounting import BlackjackEnv, play_round
    from agents import (basic_strategy_with_deviations,
                        bet_features_from_composition)
    from exact_ev import comp10

    random.seed(seed)
    np.random.seed(seed)
    env = BlackjackEnv(num_decks=num_decks)
    feats, tcs, comps = [], [], []
    hand = 0
    while len(comps) < n:
        pre = env.begin_round()
        if hand % gap == 0:
            feats.append(bet_features_from_composition(
                pre['card_distribution'], pre['cards_remaining'],
                pre['total_cards']))
            tcs.append(pre['true_count'])
            comps.append(comp10(pre['card_distribution']))
        play_round(env, basic_strategy_with_deviations)
        hand += 1
    return (np.array(feats, dtype=np.float32),
            np.array(tcs, dtype=np.float32),
            np.array(comps, dtype=np.int64))


def _label(comps):
    from exact_ev import round_ev
    cache = {}
    out = np.zeros(len(comps), dtype=np.float64)
    for i, c in enumerate(comps):
        key = tuple(int(x) for x in c)
        if key not in cache:                 # every shoe starts identical
            cache[key] = round_ev(c)
        out[i] = cache[key]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--num-comps', type=int, default=12000)
    p.add_argument('--gap', type=int, default=7,
                   help='hands of play between sampled compositions')
    p.add_argument('--num-decks', type=int, default=8)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=str, default='bet_train.npz')
    a = p.parse_args()

    print(f"Sampling {a.num_comps:,} pre-deal compositions (seed {a.seed})...")
    feats, tcs, comps = sample_compositions(a.num_comps, a.gap, a.seed,
                                            a.num_decks)

    print(f"Exact EV for each, {a.workers} workers...")
    t0 = time.time()
    if a.workers > 1:
        chunks = np.array_split(np.arange(len(comps)), a.workers * 8)
        with mp.get_context('spawn').Pool(a.workers) as pool:
            parts = pool.map(_label, [comps[idx] for idx in chunks])
        evs = np.concatenate(parts)
    else:
        evs = _label(comps)
    dt = time.time() - t0
    print(f"  done in {dt / 60:.1f} min ({dt / len(comps) * 1000:.0f} ms each)")
    print(f"  true EV: mean {evs.mean() * 100:+.3f}%  sd {evs.std() * 100:.3f}%  "
          f"range [{evs.min() * 100:+.2f}%, {evs.max() * 100:+.2f}%]")
    print(f"  corr(Hi-Lo true count, true EV) = {np.corrcoef(tcs, evs)[0, 1]:.4f}")
    np.savez(a.out, bet_features=feats, true_count=tcs,
             true_ev=evs.astype(np.float32), comp10=comps.astype(np.int16),
             cards_remaining=comps.sum(axis=1).astype(np.int16))
    print(f"Saved -> {a.out}")


if __name__ == '__main__':
    main()
