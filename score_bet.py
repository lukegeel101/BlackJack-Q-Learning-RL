"""Score betting signals against an exact-EV benchmark (gen_bet_dataset.py).

The payoff is the exact EV of each round, not a realized result, so nothing
here is noisy except which compositions happened to be sampled; the
confidence intervals are bootstrap intervals over compositions.

For each signal:
  * betting correlation : corr(signal, true EV)
  * EV RMSE             : error of the signal's EV estimate
  * edge, rank-matched  : sum(bet * true EV) / sum(bet), with every signal
                          forced onto the identical multiset of bets (the
                          Hi-Lo ramp's), allocated by its own ranking. The
                          "perfect" row allocates by the true EV itself and
                          is the ceiling for that bet multiset.

Run:
    python score_bet.py --bench bet_bench.npz --models bet_value_net.pt
"""
import argparse

import numpy as np
import torch

from agents import load_bet_value_net, count_based_bet


def rank_matched(signal, bets):
    """`bets` reallocated so the largest go to the highest `signal`."""
    out = np.empty_like(bets)
    out[np.argsort(signal, kind='stable')] = np.sort(bets)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bench', default='bet_bench.npz')
    p.add_argument('--models', nargs='+', default=['bet_value_net.pt'])
    p.add_argument('--unit', type=int, default=50)
    p.add_argument('--max-units', type=int, default=50)
    p.add_argument('--boot', type=int, default=2000)
    a = p.parse_args()

    d = np.load(a.bench)
    feats = d['bet_features'].astype(np.float32)
    tc = d['true_count'].astype(np.float64)
    ev = d['true_ev'].astype(np.float64)
    n = len(ev)
    print(f"benchmark: {n:,} compositions, exact EV mean {ev.mean() * 100:+.3f}% "
          f"sd {ev.std() * 100:.3f}%\n")

    hilo_bets = np.array([count_based_bet(t, a.unit, a.max_units) for t in tc],
                         dtype=np.float64)
    slope, intercept = np.polyfit(tc, ev, 1)

    signals = {'Hi-Lo true count': (tc, slope * tc + intercept, hilo_bets)}
    for path in a.models:
        net, _ = load_bet_value_net(path)
        with torch.no_grad():
            pred = net(torch.from_numpy(feats)).numpy().astype(np.float64)
        signals[path.split('/')[-1]] = (pred, pred, rank_matched(pred, hilo_bets))
    signals['perfect (true EV)'] = (ev, ev, rank_matched(ev, hilo_bets))

    def stats(idx):
        out = {}
        for name, (sig, est, bets) in signals.items():
            out[name] = (np.corrcoef(sig[idx], ev[idx])[0, 1],
                         (bets[idx] * ev[idx]).sum() / bets[idx].sum() * 100)
        return out

    full = stats(np.arange(n))
    rng = np.random.default_rng(0)
    boots = [stats(rng.integers(0, n, n)) for _ in range(a.boot)]

    print(f"{'signal':<24}{'bet corr':>10}{'EV RMSE':>10}{'edge':>9}"
          f"   vs Hi-Lo: corr and edge, 95% CI")
    base = 'Hi-Lo true count'
    for name, (sig, est, bets) in signals.items():
        rmse = np.sqrt(((est - ev) ** 2).mean()) * 100
        line = (f"{name:<24}{full[name][0]:>10.4f}{rmse:>9.4f}%"
                f"{full[name][1]:>8.3f}%")
        if name != base:
            dc = np.array([b[name][0] - b[base][0] for b in boots])
            de = np.array([b[name][1] - b[base][1] for b in boots])
            lc, hc = np.percentile(dc, [2.5, 97.5])
            le, he = np.percentile(de, [2.5, 97.5])
            line += (f"   corr {full[name][0] - full[base][0]:+.4f} "
                     f"[{lc:+.4f}, {hc:+.4f}]  edge "
                     f"{full[name][1] - full[base][1]:+.3f}% [{le:+.3f}, {he:+.3f}]")
        print(line)


if __name__ == '__main__':
    main()
