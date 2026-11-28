"""Exact expected value of a blackjack round from the pre-deal composition.

`round_ev(comp)` returns the expected result, per unit bet, of the next round
dealt from a shoe with composition `comp`, when the player plays every hand
optimally for that exact composition. It is a combinatorial calculation, not
a simulation: there is no sampling noise.

It exists because the realized result of a round has a standard deviation of
about 1.15 bets while the quantity a bettor cares about, the round's EV,
varies by about 0.02 across a shoe. Learning or scoring a betting signal from
realized outcomes therefore needs millions of hands; with exact labels a few
thousand compositions are enough, and the benchmark has no noise ceiling.

Conventions (identical to optimal_policy.py, which is the slow reference
implementation this module is tested against):

  * 10 ranks: 2..9, T (10/J/Q/K), A.
  * The player's draws are uniform over the unseen cards.
  * The dealer's hole card is one of the unseen cards; after a peek on a ten
    or ace it is known not to complete a natural.
  * Splits: each half is played as a normal two-card hand with doubling
    allowed, no re-split. Split aces receive one card each.
  * Late surrender on the first two cards. Naturals pay 3:2.

How it is fast
--------------
Probabilities of card sequences drawn without replacement depend only on the
multiset of cards drawn, so both sides are organized by multiset:

  * every dealer hand is a multiset of drawn cards with a fixed number of
    valid draw orders, enumerated once (it does not depend on the shoe);
  * every player hand is a multiset, and the optimal hit/stand value is a
    dynamic program over the ~3,000 multisets that total 21 or less.

The inner loops are compiled with numba. About 0.7 s per composition on a
laptop core.
"""

import numpy as np
from numba import njit

RANK_VALUES = np.array([2, 3, 4, 5, 6, 7, 8, 9, 10, 11], dtype=np.int64)
T_IDX, A_IDX = 8, 9
_MAX_MULT = 24          # more copies of one rank than any hand can hold
_FEATURE_TO_RANK = {'2': 0, '3': 1, '4': 2, '5': 3, '6': 4, '7': 5, '8': 6,
                    '9': 7, '10': 8, 'J': 8, 'Q': 8, 'K': 8, 'A': 9}


# ---------------------------------------------------------------------------
# Shoe-independent tables (built once, in pure Python)
# ---------------------------------------------------------------------------

def _add(total, soft, rank):
    total += int(RANK_VALUES[rank])
    soft += 1 if rank == A_IDX else 0
    while total > 21 and soft > 0:
        total -= 10
        soft -= 1
    return total, soft


def _build_player_tables():
    """All multisets of ranks whose minimum total (aces as 1) is <= 21."""
    hands = []

    def rec(start, counts, min_total):
        hands.append(tuple(counts))
        for r in range(start, 10):
            add = 1 if r == A_IDX else int(RANK_VALUES[r])
            if min_total + add <= 21:
                counts[r] += 1
                rec(r, counts, min_total + add)
                counts[r] -= 1

    rec(0, [0] * 10, 0)
    hands.sort(key=lambda c: (sum(c), c))           # fewer cards first
    index = {h: i for i, h in enumerate(hands)}
    n_hands = len(hands)
    counts = np.array(hands, dtype=np.int64)
    ncards = counts.sum(axis=1)
    total = np.zeros(n_hands, dtype=np.int64)
    child = np.full((n_hands, 10), -1, dtype=np.int64)
    for i, h in enumerate(hands):
        t, s = 0, 0
        for r in range(10):
            for _ in range(h[r]):
                t, s = _add(t, s, r)
        total[i] = t
        for r in range(10):
            nxt = list(h)
            nxt[r] += 1
            child[i, r] = index.get(tuple(nxt), -1)
    return counts, ncards, total, child, index


def _build_dealer_tables():
    """For each upcard: every multiset of cards the dealer can draw, how many
    draw orders realize it, and the final outcome (0..4 = 17..21, 5 = bust).
    Draw orders that would give the dealer a natural are excluded, because
    the peek has already ruled them out."""
    off = [0]
    ptr, ranks, cnts, sizes, weights, outs = [0], [], [], [], [], []
    for u in range(10):
        forbidden = A_IDX if u == T_IDX else (T_IDX if u == A_IDX else -1)
        found = {}

        def rec(total, soft, drawn, first):
            if total > 21:
                key = tuple(drawn)
                found[key] = (found.get(key, (0, 5))[0] + 1, 5)
                return
            if total >= 18 or (total == 17 and soft == 0):
                key = tuple(drawn)
                found[key] = (found.get(key, (0, 0))[0] + 1, total - 17)
                return
            for r in range(10):
                if first and r == forbidden:
                    continue
                t, s = _add(total, soft, r)
                drawn[r] += 1
                rec(t, s, drawn, False)
                drawn[r] -= 1

        t0, s0 = _add(0, 0, u)
        rec(t0, s0, [0] * 10, True)
        for key, (w, out) in found.items():
            for r in range(10):
                if key[r]:
                    ranks.append(r)
                    cnts.append(key[r])
            ptr.append(len(ranks))
            sizes.append(sum(key))
            weights.append(float(w))
            outs.append(out)
        off.append(len(sizes))
    return (np.array(off, dtype=np.int64), np.array(ptr, dtype=np.int64),
            np.array(ranks, dtype=np.int64), np.array(cnts, dtype=np.int64),
            np.array(sizes, dtype=np.int64), np.array(weights, dtype=np.float64),
            np.array(outs, dtype=np.int64))


_TABLES = None


def _tables():
    global _TABLES
    if _TABLES is None:
        p_counts, p_ncards, p_total, p_child, index = _build_player_tables()
        pair_index = np.array(
            [[index[tuple(sorted_counts(a, b))] for b in range(10)]
             for a in range(10)], dtype=np.int64)
        _TABLES = (p_counts, p_ncards, p_total, p_child, pair_index,
                   *_build_dealer_tables())
    return _TABLES


def sorted_counts(a, b):
    c = [0] * 10
    c[a] += 1
    c[b] += 1
    return c


# ---------------------------------------------------------------------------
# Compiled kernels
# ---------------------------------------------------------------------------

@njit(cache=True)
def _stand_ev(player_total, up, comp, n, d_off, d_ptr, d_rank, d_cnt, d_size,
              d_w, d_out, ff, den):
    """EV of standing on `player_total` against upcard `up` when the unseen
    cards are `comp` (n cards, hole card included)."""
    for r in range(10):
        ff[r, 0] = 1.0
        c = comp[r]
        for m in range(1, _MAX_MULT):
            left = c - (m - 1)
            ff[r, m] = ff[r, m - 1] * left if left > 0 else 0.0
    den[0] = 1.0
    for k in range(1, _MAX_MULT):
        left = n - (k - 1)
        den[k] = den[k - 1] * left if left > 0 else 0.0

    win = 0.0
    lose = 0.0
    for j in range(d_off[up], d_off[up + 1]):
        d = den[d_size[j]]
        if d == 0.0:
            continue
        p = d_w[j]
        for t in range(d_ptr[j], d_ptr[j + 1]):
            p *= ff[d_rank[t], d_cnt[t]]
            if p == 0.0:
                break
        if p == 0.0:
            continue
        p /= d
        out = d_out[j]
        if out == 5:
            win += p
        else:
            dealer_total = 17 + out
            if dealer_total > player_total:
                lose += p
            elif dealer_total < player_total:
                win += p

    # Condition on "no dealer natural" (the excluded draw orders).
    if up == T_IDX:
        blocked = comp[A_IDX]
    elif up == A_IDX:
        blocked = comp[T_IDX]
    else:
        blocked = 0
    if n - blocked <= 0:
        return 0.0
    return (win - lose) * n / (n - blocked)


@njit(cache=True)
def _fill(base, n_base, up, must_hold, p_counts, p_ncards, p_total, p_child,
          d_off, d_ptr, d_rank, d_cnt, d_size, d_w, d_out,
          stand, best, dbl, comp, ff, den):
    """Values for every player multiset h when the unseen cards are
    `base - h`. `must_hold` restricts the pass to hands containing that rank
    (-1 = all hands).

    stand[h] : EV of standing
    best[h]  : EV of the better of standing and hitting-then-optimal
    dbl[h]   : EV of doubling (two-card hands only)
    """
    n_hands = p_counts.shape[0]
    for h in range(n_hands - 1, 0, -1):
        if must_hold >= 0 and p_counts[h, must_hold] == 0:
            continue
        feasible = True
        for r in range(10):
            comp[r] = base[r] - p_counts[h, r]
            if comp[r] < 0:
                feasible = False
        if not feasible:
            stand[h] = 0.0
            best[h] = 0.0
            dbl[h] = 0.0
            continue
        n = n_base - p_ncards[h]
        total = p_total[h]
        cards = p_ncards[h]

        # Standing on 11 or less is never better than hitting, so it is only
        # evaluated where a double can land on it (three cards or fewer).
        if total >= 12 or cards <= 3:
            s = _stand_ev(total, up, comp, n, d_off, d_ptr, d_rank, d_cnt,
                          d_size, d_w, d_out, ff, den)
        else:
            s = -2.0
        stand[h] = s

        if total == 21 or n <= 0:
            best[h] = s
        else:
            hit = 0.0
            for r in range(10):
                c = comp[r]
                if c == 0:
                    continue
                ch = p_child[h, r]
                hit += c / n * (-1.0 if ch < 0 else best[ch])
            best[h] = hit if hit > s else s

        if cards == 2 and n > 0:
            d = 0.0
            for r in range(10):
                c = comp[r]
                if c == 0:
                    continue
                ch = p_child[h, r]
                d += c / n * (-1.0 if ch < 0 else stand[ch])
            dbl[h] = 2.0 * d


@njit(cache=True)
def _round_ev(comp0, p_counts, p_ncards, p_total, p_child, pair_index,
              d_off, d_ptr, d_rank, d_cnt, d_size, d_w, d_out, cells):
    """Expected result of the next round under optimal play. Also fills
    cells[up, a, b] (a <= b) with the optimal EV of each starting hand,
    conditional on no dealer natural."""
    n_hands = p_counts.shape[0]
    stand = np.zeros(n_hands)
    best = np.zeros(n_hands)
    dbl = np.zeros(n_hands)
    s_stand = np.zeros(n_hands)
    s_best = np.zeros(n_hands)
    s_dbl = np.zeros(n_hands)
    comp = np.zeros(10, dtype=np.int64)
    base = np.zeros(10, dtype=np.int64)
    ff = np.zeros((10, _MAX_MULT))
    den = np.zeros(_MAX_MULT)

    n0 = comp0.sum()
    ev = 0.0
    for up in range(10):
        if comp0[up] == 0:
            continue
        p_up = comp0[up] / n0
        for r in range(10):
            base[r] = comp0[r]
        base[up] -= 1
        n1 = n0 - 1

        _fill(base, n1, up, -1, p_counts, p_ncards, p_total, p_child,
              d_off, d_ptr, d_rank, d_cnt, d_size, d_w, d_out,
              stand, best, dbl, comp, ff, den)

        for a in range(10):
            if base[a] == 0:
                continue
            for b in range(a, 10):
                cb = base[b] - (1 if a == b else 0)
                if cb <= 0:
                    continue
                p_hand = base[a] / n1 * cb / (n1 - 1)
                if a != b:
                    p_hand *= 2.0
                n2 = n1 - 2
                player_natural = (a == T_IDX and b == A_IDX)

                # Unseen cards once the player's two cards are out.
                if up == T_IDX:
                    blocked = base[A_IDX] - (1 if a == A_IDX else 0) \
                        - (1 if b == A_IDX else 0)
                elif up == A_IDX:
                    blocked = base[T_IDX] - (1 if a == T_IDX else 0) \
                        - (1 if b == T_IDX else 0)
                else:
                    blocked = 0
                p_dealer_natural = blocked / n2

                if player_natural:
                    value = 1.5
                else:
                    h = pair_index[a, b]
                    value = best[h]
                    if dbl[h] > value:
                        value = dbl[h]
                    if value < -0.5:
                        value = -0.5                      # late surrender
                    if a == b:
                        # Unseen cards after both pair cards are out.
                        split = 0.0
                        n_split = n2
                        if a == A_IDX:
                            # One card each, forced stand.
                            for x in range(10):
                                cx = base[x] - (2 if x == a else 0)
                                if cx <= 0:
                                    continue
                                for r in range(10):
                                    comp[r] = base[r]
                                comp[a] -= 2
                                comp[x] -= 1
                                total = 12 if x == A_IDX else 11 + RANK_VALUES[x]
                                split += cx / n_split * _stand_ev(
                                    total, up, comp, n_split - 1, d_off,
                                    d_ptr, d_rank, d_cnt, d_size, d_w, d_out,
                                    ff, den)
                        else:
                            # Each half is the hand {a, x} played with one
                            # more `a` already gone from the shoe.
                            base[a] -= 1
                            _fill(base, n1 - 1, up, a, p_counts, p_ncards,
                                  p_total, p_child, d_off, d_ptr, d_rank,
                                  d_cnt, d_size, d_w, d_out,
                                  s_stand, s_best, s_dbl, comp, ff, den)
                            for x in range(10):
                                cx = base[x] - (1 if x == a else 0)
                                if cx <= 0:
                                    continue
                                hx = pair_index[a, x]
                                v = s_best[hx]
                                if s_dbl[hx] > v:
                                    v = s_dbl[hx]
                                split += cx / n_split * v
                            base[a] += 1
                        split *= 2.0
                        if split > value:
                            value = split

                cells[up, a, b] = value
                natural_result = 0.0 if player_natural else -1.0
                ev += p_up * p_hand * (p_dealer_natural * natural_result
                                       + (1.0 - p_dealer_natural) * value)
    return ev


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def comp10(card_counts) -> np.ndarray:
    """10-rank composition from a 13-rank dict (as produced by the env) or
    from a length-10 sequence."""
    if isinstance(card_counts, dict):
        out = np.zeros(10, dtype=np.int64)
        for value, count in card_counts.items():
            out[_FEATURE_TO_RANK[value]] += int(count)
        return out
    out = np.asarray(card_counts, dtype=np.int64)
    assert out.shape == (10,)
    return out.copy()


def round_ev(card_counts) -> float:
    """Exact optimal-play EV of the next round, per unit bet."""
    cells = np.zeros((10, 10, 10))
    return float(_round_ev(comp10(card_counts), *_tables(), cells))


def round_ev_cells(card_counts):
    """(round EV, cells) where cells[up, a, b] (a <= b, rank indices) is the
    optimal EV of that starting hand given no dealer natural."""
    cells = np.full((10, 10, 10), np.nan)
    ev = float(_round_ev(comp10(card_counts), *_tables(), cells))
    return ev, cells


if __name__ == '__main__':
    import time
    fresh = [32] * 8 + [128, 32]
    t0 = time.time()
    print(f"fresh 8-deck shoe: {round_ev(fresh) * 100:+.4f}%  "
          f"(first call, includes compilation: {time.time() - t0:.1f}s)")
    t0 = time.time()
    for _ in range(5):
        round_ev(fresh)
    print(f"{(time.time() - t0) / 5 * 1000:.0f} ms per composition")
