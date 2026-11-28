# Accuracy findings

This is the full record of how the agents were measured, what the measurements showed, and what an earlier version of this project got wrong.
Every number here can be regenerated with the commands in the README.

## Summary

- An audit of the earlier version found that its headline result was produced by a simulator bug: the features handed to the networks leaked the dealer's hole card, and the RL network learned to read it.
- A second simulator bug corrupted the Hi-Lo running count on about two thirds of hands, which handicapped the human-style counter.
- Three errors in the strategy tables made that counter weaker still, and most of the distilled network's measured advantage over it came from correcting them.
- With all of that fixed, the picture is simple and unsurprising.
  The RL network plays worse than basic strategy and loses money relative to the counter.
  The solver-distilled network plays slightly better than a full index-play counter.
  A betting network trained on exact EV is an almost perfect EV predictor, and that is worth about a tenth of a percent of edge over Hi-Lo at matched bets.
- The integrated agent leads the counter by +0.134% edge (95% CI +0.021 to +0.247) over 72 seeds of 100,000 hands, at the same average bet and the same risk.

## Why money is the wrong yardstick

One round of blackjack has a standard deviation of about 1.15 bets.
With a 1-50 bet spread the per-hand standard deviation is about $283 on an average bet of $100.
The differences between the counting agents are a few cents per hand.
Seven million hands per agent are needed to resolve a difference of 0.13% of edge, and a single 200,000-hand run resolves nothing.

So every claim below rests on a measurement with no outcome noise, and money is reported last, as a consistency check.

- **Play quality** is scored against the exact expectimax solver (`optimal_policy.py`).
  For each decision state the solver gives the exact EV of every legal action for the exact composition of unseen cards.
  EV-loss is the EV of the optimal action minus the EV of the chosen action, averaged over states.
  Zero is perfect play.
- **Bet quality** is scored against the exact EV of the next round computed from the pre-deal composition (`exact_ev.py`).
  Betting correlation is the correlation between a signal and that exact EV.

## The measurement tools were validated against each other

A measurement tool that has never been checked is only an assumption, so each one is tied to an independent implementation.

| Check | Result |
|---|---|
| Compiled solver (`exact_ev.py`) against the reference solver (`optimal_policy.py`), cell by cell | agree to 1e-10 on every cell compared |
| Exact round EV against the simulator, 150 shoes replayed 20,000 times each | simulated minus exact = +0.022% (SE 0.067%); standardized differences have SD 0.988 |
| Exact EV of a fresh 8-deck shoe (optimal play, no re-split) | -0.607% |
| Flat-bet basic strategy in the simulator, 7.2M hands | -0.642% (95% CI half-width 0.076%) |

The simulator and the solver share no code beyond the rank constants, so their agreement is evidence that both implement the same game.
Flat-bet basic strategy is expected to sit about 0.2% below the hand-weighted optimal-play EV of -0.37% (see the betting section), which is where it lands.

## Play quality

15,000 held-out decision states, sampled under basic strategy + index play and labelled by the solver (`optimal_dataset_heldout.npz`, scored by `score_play.py`).
The networks were trained on a separate 30,000-state set.

| Policy | EV-loss per decision | Agrees with optimal | Gain over index play (95% CI) |
|---|---:|---:|---:|
| Basic strategy | 0.00144 | 95.10% | -0.00045 (-0.00058, -0.00033) |
| Basic strategy + index plays (Agent 2) | 0.00099 | 96.16% | reference |
| Distilled net, hybrid at margin 0.05 (Agent 4) | 0.00085 | 96.19% | +0.00014 (+0.00005, +0.00023) |
| Distilled net, hybrid at margin 0.02 | 0.00074 | 96.37% | +0.00025 (+0.00013, +0.00038) |
| Distilled net alone | 0.00086 | 96.17% | +0.00013 (-0.00002, +0.00028) |
| RL DQN, hybrid at margin 0.05 (Agent 3) | 0.00376 | 91.91% | -0.00277 (-0.00307, -0.00246) |
| RL DQN alone | 0.00732 | 88.14% | -0.00633 (-0.00681, -0.00587) |

What this says:

- **Index plays are worth having.**
  They remove about a third of basic strategy's EV-loss.
- **The distilled network adds a small, real improvement on top.**
  At the shipped margin it overrides 0.83% of decisions and halves the EV-loss on those (0.0309 to 0.0142).
  A looser margin of 0.02 does better on this set, but the margin was fixed at 0.05 before these labels existed and the lower value has not been confirmed on a third set, so 0.05 is what ships.
- **The RL network's overrides cost EV.**
  It overrides 6.3% of decisions, and on those the index play was already optimal 83% of the time while the network's choice was optimal 16% of the time.
  Learning action values from one noisy money result per hand cannot resolve differences of a few hundredths of a bet.
- **No single strategy cell dominates the remaining loss.**
  The costliest cell of the index policy is 4% of its total loss.
  What remains is composition dependence that a one-dimensional count cannot express.

## Bet quality

2,500 held-out pre-deal compositions sampled from natural play, each labelled with its exact round EV (`bet_bench.npz`, scored by `score_bet.py`).
The betting network was trained on a separate 10,000 compositions.

| Signal | Correlation with true EV | EV RMSE | Edge at matched bets |
|---|---:|---:|---:|
| Hi-Lo true count | 0.9406 | 0.486% | 1.791% |
| Composition net (`bet_value_net.pt`) | 0.9994 | 0.049% | 1.891% |
| Perfect knowledge of the true EV | 1.0000 | 0 | 1.892% |

"Edge at matched bets" forces every signal onto the identical multiset of bets (the Hi-Lo ramp's) and lets it choose only which rounds get the large ones.

- **The composition network is, for betting purposes, perfect.**
  Its correlation gain over Hi-Lo is +0.059 (95% CI +0.052 to +0.066).
- **Perfect is not worth much.**
  Even exact knowledge of every round's EV adds only +0.10% of edge over Hi-Lo with the same bets (95% CI +0.002 to +0.198), because Hi-Lo already ranks rounds nearly correctly.
  The network's own edge gain is +0.099% (95% CI -0.004 to +0.202).
- **Hi-Lo's 0.94 is the textbook figure.**
  The count's betting correlation is usually quoted near 0.97 for the simpler question of predicting advantage from card removal; against exact optimal-play EV over real shoe states it measures 0.94.
- The hand-weighted mean of the exact EV is about -0.37%, better than the fresh-shoe -0.607%, because optimal play gains more from the composition the deeper the shoe is dealt.

Training on exact labels changed the economics of this model.
The earlier version regressed realized outcomes: 5 million hands and a 256-wide net reached a correlation that a noisy benchmark capped near 0.75.
With exact labels, 10,000 compositions and seven seconds of training reach 0.9994.

## Money, as a consistency check

72 seeds of 100,000 hands per agent, shared shoes, $50 unit, 1-50 spread (`compare_integrated.py`).
Edge is profit divided by money actually wagered.

| Agent | Edge | $/hand | Avg bet | SD per hand |
|---|---:|---:|---:|---:|
| 1. Flat-bet basic | -0.642% | -0.32 | $50.0 | $57 |
| 2. Hi-Lo counter | +1.201% | +1.21 | $100.9 | $283 |
| 3. RL DQN | +0.808% | +0.82 | $101.2 | $290 |
| 4. Integrated | +1.335% | +1.35 | $100.6 | $285 |

Paired by seed against the counter:

| Agent | Seeds | Edge difference | 95% CI |
|---|---|---:|---:|
| Integrated | 1-24 (first run) | +0.209% | +0.031 to +0.386 |
| Integrated | 101-148 (replication) | +0.097% | -0.051 to +0.244 |
| Integrated | all 72 | +0.134% | +0.021 to +0.247 |
| RL DQN | all 72 | -0.393% | -0.600 to -0.186 |

The first 24-seed run was encouraging enough to distrust, so it was repeated on 48 fresh seeds before being written down.
The replication came in at about half the first estimate and is not significant by itself, which is the usual fate of a first estimate.
The pooled figure, +0.134%, is the one to quote.

It also matches what the noise-free measurements predict.
The betting benchmark puts the allocation gain near +0.10%, and the play gain of 0.00014 per decision is worth a further few hundredths of a percent.
A money result that agrees with an independent prediction is worth more than one that merely clears a significance threshold.

The integrated agent's quantile ramp reproduces the counter's bet distribution, so the comparison is at equal risk: average bets of $100.6 and $100.9, and per-hand standard deviations of $285 and $283.

## What the earlier version got wrong

The earlier README reported Agent 3 (the RL DQN) at +2.06% edge against the counter's +0.99%, and explained the gap as a "shoe flow" side effect of playing differently.
An audit on 2026-11-27 found the real causes.
The figures below were measured on the earlier code (commit `680f352`) by subclassing its environment, over 24 seeds of 100,000 hands.

### 1. The features leaked the dealer's hole card

On a ten or ace upcard the old environment dealt the hole card out of the shoe at the start of the round.
`card_distribution` was built from the cards left in the shoe, so it excluded the hole card.
The Hi-Lo running count did not include the hole card either, so comparing the count with the composition revealed whether the hidden card was low, neutral or high.
The RL network was trained on money outcomes in that environment and learned to use it.

| Hard 12-16 against a dealer ten | Hole card 2-6 | Hole card 7-9 | Hole card ten |
|---|---:|---:|---:|
| RL DQN stands or surrenders | 81.4% | 55.3% | 38.8% |
| Basic strategy | 27.2% | 27.2% | 27.2% |

Holding the visible cards fixed and swapping only the hidden card (a 5 for a king) changed the RL network's action in 26.5% of its decisions against a ten or ace.
For the distilled network the figure was 0.25%, because its training labels came from a solver that did not know the hole card.

This also explains the earlier finding that the RL network's overrides looked wrong to the solver while making money.
They were wrong for a player who cannot see the hole card, and right for one who can.

### 2. The running count skipped the hole card

When the player busted or surrendered against a ten or ace, the dealer never played and the hole card was never counted.
The kept count was wrong on 66.9% of hands, by an average of 1.16 running-count points, and by about one true-count unit in the last deck before the cut card.
The counter was betting on a corrupted count; the composition-aware agents were not affected.

The "shoe flow" table in the earlier README was this bug seen from the other side.
The RL network hit more often when the hole card was a ten, busted more often, and so left more tens uncounted, which inflated its count and its bets.

### 3. Each fix, measured

| Environment | Hi-Lo counter | RL DQN | Integrated |
|---|---:|---:|---:|
| As shipped | +0.991% | +2.062% | +1.174% |
| Hole card hidden from the features | +0.991% | -0.086% | +1.196% |
| Hole card always counted | +1.241% | +1.886% | +1.203% |
| Both | +1.241% | +0.333% | +1.227% |

Hiding the hole card removed 2.15 points of the RL network's edge (95% CI half-width 0.27).
Counting it properly added 0.25 points to the counter (half-width 0.17).
With both fixes the earlier integrated agent was level with the counter (-0.01, half-width 0.27) and bet $93 against the counter's $100, because its ramp had been calibrated against the corrupted count.

### 4. The baseline strategy tables had three errors

Scored against the earlier solver labels:

- Index plays such as "stand on 16 against 10 at a true count of 0 or more" replaced a legal surrender.
  Surrender was optimal in 95-100% of those states and the error cost about 0.04 bets each time.
- The "double, else stand" fallback was applied to every soft hand.
  Soft 13-17 that can no longer double must hit, and standing cost about 0.18 bets each time.
- The hit indices for hard 14 against 4, 5 and 6 were set near -2 instead of their deep-negative values.
  The solver agreed with those hits 5-29% of the time.

Together these were 36% of the baseline's EV-loss.
About 40% of the distilled network's overrides fell in those cells and they supplied about 80% of its measured gain.
The earlier claim that distillation cut EV-loss by 30-38% was mostly a measurement of the baseline's bugs.
Against the corrected baseline the gain is 14% at the shipped margin.

### 5. Smaller corrections

- With four hands already in play, a request to split was silently played as a hit.
- The earlier betting benchmark was a Monte-Carlo estimate whose own noise capped the observable correlation near 0.78, which is why Hi-Lo appeared to score 0.70.
- The earlier video script printed edge as profit divided by hands times the unit bet, which inflates any agent that ramps its bets.
- `simulate.py` seeded each agent differently while the documentation described shared shoes.
- During the audit itself, a one-off script reported the fresh-shoe optimal EV as -0.5175% because it handed the solver a composition in the wrong convention.
  The two solvers now agree on -0.607%.

## Limits of these results

- The solver and the exact EV treat a split as two hands with no re-split, while the simulator allows up to four hands.
- The solver draws the player's cards uniformly from the unseen cards and ignores the slight dependence between a dealer peek and the player's next card.
- Insurance is not modelled, so the most valuable index play of all is absent for every agent.
- The simulation is heads-up, with one player and a fixed penetration.
- Bet sizing follows a fixed ramp, not a bankroll-optimal one, so the money comparison says nothing about risk of ruin.
- The RL network was trained once, for one million episodes with one seed.
  The result says this training setup does not beat index play; it does not say no RL method could.
