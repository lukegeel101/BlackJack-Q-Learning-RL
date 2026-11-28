"""Calibrate the betting net's quantile-mapped bet ramp.

Plays a stretch of hands, records the pre-deal composition and pre-deal true
count for each, and maps the net's predicted-EV RANKING onto the exact
multiset of bet sizes the Hi-Lo ramp would have used. By construction the
result has the same min, max, mean and total wagered as the Hi-Lo counter on
those hands: only the allocation of the bets differs, so a comparison between
the two is risk-matched.

The ramp must be recalibrated whenever the env's counting or the net changes;
a ramp fitted against a different count distribution is no longer matched.

Run:
    python calibrate_bet_ramp.py --model bet_value_net.pt --hands 400000
"""
import argparse
import random

import numpy as np
import torch

from cardCounting import BlackjackEnv, play_round
from agents import (basic_strategy_with_deviations, bet_features_from_composition,
                    calibrate_quantile_ramp, count_based_bet, load_bet_value_net,
                    composition_based_bet, pick_device)


def collect(hands, num_decks=8, seed=0):
    """Pre-deal betting features and true counts over `hands` of play."""
    random.seed(seed)
    np.random.seed(seed)
    env = BlackjackEnv(num_decks=num_decks)
    feats = np.zeros((hands, 15), dtype=np.float32)
    tcs = np.zeros(hands, dtype=np.float32)
    for i in range(hands):
        pre = env.begin_round()
        feats[i] = bet_features_from_composition(
            pre['card_distribution'], pre['cards_remaining'], pre['total_cards'])
        tcs[i] = pre['true_count']
        play_round(env, basic_strategy_with_deviations)
    return feats, tcs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='bet_value_net.pt')
    p.add_argument('--hands', type=int, default=400000)
    p.add_argument('--unit', type=int, default=50)
    p.add_argument('--max-units', type=int, default=50)
    p.add_argument('--seed', type=int, default=31337)
    a = p.parse_args()

    device = pick_device(None)
    net, _ = load_bet_value_net(a.model, device=device)

    print(f"Collecting {a.hands:,} calibration hands...")
    feats, tcs = collect(a.hands, seed=a.seed)
    with torch.no_grad():
        pred = net(torch.from_numpy(feats).to(device)).cpu().numpy()

    hilo = np.array([count_based_bet(t, a.unit, a.max_units) for t in tcs],
                    dtype=np.float64)
    ramp = calibrate_quantile_ramp(pred, hilo, unit=a.unit)

    new_bets = np.array([composition_based_bet(e, ramp, a.unit, a.max_units)
                         for e in pred], dtype=np.float64)
    print(f"\n  Hi-Lo  bets: mean ${hilo.mean():.2f}  max ${hilo.max():.0f}  "
          f"total ${hilo.sum():,.0f}")
    print(f"  ramped bets: mean ${new_bets.mean():.2f}  max ${new_bets.max():.0f}  "
          f"total ${new_bets.sum():,.0f}")
    print(f"  same bet on {np.mean(new_bets == hilo) * 100:.1f}% of hands")

    ckpt = torch.load(a.model, map_location='cpu', weights_only=False)
    ckpt['ramp'] = ramp
    torch.save(ckpt, a.model)
    print(f"\nSaved quantile ramp into {a.model} "
          f"({len(ramp['ev_units'])} bet levels)")


if __name__ == '__main__':
    main()
