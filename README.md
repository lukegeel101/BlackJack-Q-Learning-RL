<div align="center">

# Blackjack Intelligence Lab

### Can an AI that sees every card left in the shoe outperform a professional card counter?

[![CI](https://github.com/lukegeel101/BlackJack-Q-Learning-RL/actions/workflows/ci.yml/badge.svg)](https://github.com/lukegeel101/BlackJack-Q-Learning-RL/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Luke%20Geel-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/luke-geel/)

**A blackjack simulator, two exact solvers, a reinforcement-learning agent, a solver-distilled agent, and the measurements that tell them apart.**

[Results](#the-headline-numbers) | [The bug](#the-bug-that-made-the-first-headline) | [How it works](#how-it-works) | [Run it](#run-it-yourself) | [Full findings](ACCURACY_FINDINGS.md)

<a href="blackjack_results.mp4">
  <img src="blackjack_results_thumb.jpg" alt="Cumulative profit of four blackjack agents over 200,000 hands on one seed" width="100%" />
</a>

</div>

Four blackjack agents play the same shuffled shoes, from flat-bet basic strategy up to a player whose bets and plays both come from models that see the exact composition of the unseen cards.

The short answer is yes, barely, and not the way this project first claimed.
The first version reported a reinforcement-learning agent beating a Hi-Lo counter by a wide margin.
That result was a bug: the agent's inputs leaked the dealer's face-down card, and it had learned to read it.
With the simulator fixed, the RL agent loses to the counter, and a different agent built from exact solvers beats the counter by about an eighth of a percent.

> [!IMPORTANT]
> The chart above is one 200,000-hand run and is an illustration, not a result.
> Per-run profit swings are larger than the differences between the counting agents.
> The conclusions below come from exact, noise-free measurements, with money as a final check.

## The headline numbers

72 seeds of 100,000 hands per agent (7.2M hands each), identical shoes for every agent, 8 decks, dealer hits soft 17, $50 unit with a 1-50 bet spread.
Edge is profit divided by money actually wagered.

| Agent | Strategy | Edge | $/hand | Avg bet |
|---|---|---:|---:|---:|
| 1. Flat-bet Basic | Basic strategy, flat $50 | **-0.642%** | -$0.32 | $50 |
| 2. Hi-Lo Counter | Basic + Hi-Lo index plays + bet ramp | **+1.201%** | +$1.21 | $101 |
| 3. RL DQN | Hi-Lo ramp, Dueling QR-DQN overrides the play | **+0.808%** | +$0.82 | $101 |
| 4. **Integrated** | Composition-aware bet + solver-distilled play | **+1.335%** | +$1.35 | $101 |

Paired by seed against the Hi-Lo counter:

- **Integrated: +0.134% edge, 95% CI +0.021 to +0.247.**
  It bets the same amounts as the counter (the bet distribution is copied exactly) and takes the same risk, so the gain is from allocating those bets and playing those hands better.
- **RL DQN: -0.393% edge, 95% CI -0.600 to -0.186.**
  Its overrides of basic strategy cost money.

The integrated agent's lead was first measured at +0.209% on 24 seeds.
Rather than publish that, the comparison was repeated on 48 fresh seeds, which gave +0.097% and was not significant alone.
The pooled +0.134% is the number to trust, and it agrees with what the exact measurements below predict (about +0.10% from betting and a few hundredths from play).

## The bug that made the first headline

The first version of this README reported Agent 3 at **+2.06%** edge against the counter's +0.99%.
An audit found that the number came from the simulator, not from the agent's skill.

**The hole card leaked.**
On a ten or ace upcard the old environment dealt the dealer's hole card out of the shoe before the player acted, and the composition features were built from what was left in the shoe.
The running count did not include that card.
The mismatch between the two told the network whether the hidden card was low or high, and a network trained on money outcomes found it.

| Hard 12-16 against a dealer ten | Hole card 2-6 | Hole card 7-9 | Hole card ten |
|---|---:|---:|---:|
| Old RL DQN stands or surrenders | 81.4% | 55.3% | 38.8% |
| Basic strategy | 27.2% | 27.2% | 27.2% |

Swapping only the hidden card changed its action in 26.5% of decisions against a ten or ace.
Hiding the card properly took its edge from +2.06% to -0.09%.

**The count was corrupted too.**
When the player busted or surrendered, the hole card was never added to the Hi-Lo count.
The count was wrong on two thirds of hands, which handicapped the counter this project was trying to beat.

**And the baseline had strategy errors.**
Index plays overrode surrender, soft hands stood after a hit, and three hit indices were far too loose.

The exact solver had flagged the RL agent's plays as wrong all along.
They were wrong for a player who cannot see the hole card.
The original explanation for the profit ("shoe flow") was a side effect of the second bug.
[ACCURACY_FINDINGS.md](ACCURACY_FINDINGS.md) has the full record, including each fix measured separately.

## Watch it play

<p align="center">
  <video src="https://github.com/lukegeel101/BlackJack-Q-Learning-RL/raw/main/blackjack_results.mp4" controls autoplay muted loop width="100%"></video>
</p>

One 200,000-hand run on seed 42, all four agents on the same shoes:

| Agent | Edge | Net at $50 unit | Avg bet |
|---|---:|---:|---:|
| 1. Flat-bet Basic | -0.873% | -$87,275 | $50.00 |
| 2. Hi-Lo Counter | +0.625% | +$126,375 | $101.15 |
| 3. RL DQN | +1.122% | +$228,175 | $101.72 |
| 4. Integrated | +1.293% | +$258,800 | $100.07 |

On this seed the RL agent finishes well ahead of the counter, the opposite of the 72-seed result.
That is the point of the warning above.

**One seed is not evidence.**
The ordering of the three counting agents changes from seed to seed.
The video shows the setup and the scale of the variance; the tables above and below are the results.

---

## How it works

### The environment (`cardCounting.py`)

- 8-deck shoe, reshuffled after 350 of 416 cards (about 84% penetration)
- Dealer hits soft 17, blackjack pays 3:2, double after split, late surrender
- Split to four hands; split aces get one card each
- US peek: on a ten or ace upcard the dealer checks for a natural before the player acts

The environment is strict about information.
The dealer's hole card is dealt face down every round and stays hidden until the round settles.
The composition an agent is given is the set of cards it has not seen, which includes the hole card without revealing it, and the Hi-Lo count includes every card that has been turned over.
Both rules have tests, including one that deals the same visible cards with two different hole cards and requires every agent to act identically.

### The agents (`agents.py`)

**Agent 1, `FlatBetBasicStrategyAgent`.**
Multi-deck H17 basic strategy, flat bet.

**Agent 2, `CountingBasicStrategyAgent`.**
The same chart plus Hi-Lo index plays: the Illustrious 18, Fab 4 surrender indices, and a few extra hard, soft and pair indices.
Bets follow a 1-50 unit ramp keyed to the true count before the deal.
This is what a skilled human counter does, and it is the bar to beat.

**Agent 3, `DQNCardCountingAgent`.**
Agent 2's bets.
Plays come from Agent 2's strategy unless a Dueling QR-DQN, trained by reinforcement learning on money outcomes, prefers another action by at least 0.05 bets.
The network sees a 34-feature state: 8 game features plus the count and share of each of the 13 ranks among the unseen cards.

**Agent 4, `IntegratedCardCountingAgent`.**
- **Bet:** `BetValueNet` predicts the next round's EV from the pre-deal composition.
  A quantile ramp maps its ranking onto exactly the bet sizes the Hi-Lo ramp uses, so the two agents wager the same amounts and differ only in which rounds get the big bets.
- **Play:** the same hybrid as Agent 3, with a network distilled from exact solver EVs instead of trained by RL.

### The solvers

**`optimal_policy.py`** is an exact expectimax solver.
Given a decision state and the exact unseen composition it returns the true EV of every legal action.
It is the ground truth for play quality.

**`exact_ev.py`** computes the exact EV of the next round from a pre-deal composition, under optimal play, in under a second.
It organizes both the dealer's and the player's hands by multiset, since the probability of a sequence drawn without replacement depends only on which cards were drawn, and compiles the inner loops with numba.
It is the ground truth for bet quality, and it is tested cell by cell against the first solver.

---

## What the numbers actually say

### 1. Money is the wrong yardstick

One round has a standard deviation of about 1.15 bets.
With the bet ramp, that is about $283 per hand on a $100 average bet, while the agents differ by cents per hand.
So the claims rest on two measurements that have no outcome noise at all.

### 2. Play quality, against the exact solver

15,000 held-out decision states, each with the exact EV of every legal action.
EV-loss is how much EV the chosen action gives up against the optimal one; zero is perfect.

| Policy | EV-loss per decision | Agrees with optimal |
|---|---:|---:|
| Basic strategy | 0.00144 | 95.1% |
| Basic + index plays (Agent 2) | 0.00099 | 96.2% |
| **Distilled net hybrid (Agent 4)** | **0.00085** | 96.2% |
| RL DQN hybrid (Agent 3) | 0.00376 | 91.9% |

The distilled network's gain over index play is small and real (95% CI +0.00005 to +0.00023).
It overrides fewer than 1 in 100 decisions and halves the EV-loss on those.

The RL network overrides 6% of decisions, and on those the index play was already optimal 83% of the time.
One noisy money result per hand cannot teach differences of a few hundredths of a bet.

### 3. Bet quality, against exact round EV

2,500 held-out pre-deal compositions, each with its exact EV.
"Edge at matched bets" gives every signal the same set of bets and lets it choose only which rounds get the large ones.

| Betting signal | Correlation with true EV | Edge at matched bets |
|---|---:|---:|
| Hi-Lo true count | 0.9406 | 1.791% |
| **Composition net** | **0.9994** | **1.891%** |
| Perfect knowledge | 1.0000 | 1.892% |

The composition network is effectively a perfect EV predictor.
Trained on exact labels, 10,000 compositions and seven seconds are enough; the earlier version used 5 million noisy hands and got less.

The more interesting row is the last one.
Even perfect knowledge of every round's EV is worth only about +0.10% of edge over Hi-Lo with the same bets.
Hi-Lo throws away most of the composition and still ranks rounds almost correctly, which is why it has been the standard for sixty years.

### 4. The tools check each other

- The two solvers agree to 1e-10 on every cell compared.
- The exact round EV and the simulator are independent implementations; over 150 shoes replayed 20,000 times each they differ by +0.022% (SE 0.067%), with exactly the scatter sampling noise predicts.
- The money result matches the prediction from sections 2 and 3.

---

## Run it yourself

```bash
pip install -r requirements.txt        # Python 3.11
pip install -r requirements-dev.txt    # adds pytest
python -m pytest                       # about a minute
```

```bash
# Four agents on shared shoes, many seeds, paired confidence intervals
python compare_integrated.py --hands 100000 --seeds $(seq 1 24) --workers 6

# One seed, with a plot
python simulate.py --hands 200000 --seed 42

# Noise-free scoring against the shipped ground truth
python score_play.py --dataset optimal_dataset_heldout.npz \
    --models dqn_agent_distilled.pt dqn_agent.pt
python score_bet.py --bench bet_bench.npz --models bet_value_net.pt
```

Reproducing the models (times are for an M-series laptop):

```bash
# Solver-labelled decision states: training and held-out (about 45 min)
python gen_optimal_dataset.py --num-states 30000 --seed 0 --out optimal_dataset.npz
python gen_optimal_dataset.py --num-states 15000 --seed 5000000 --out optimal_dataset_heldout.npz

# Distilled play net (about a minute)
python train_supervised.py --dataset optimal_dataset.npz --save-path dqn_agent_distilled.pt

# Agent 3's RL net (about 45 min)
python train_dqn.py --episodes 1000000 --epsilon-decay-episodes 800000

# Exact-EV betting data, net and ramp (about an hour, almost all of it labelling)
python gen_bet_dataset.py --num-comps 10000 --seed 1 --out bet_train.npz
python gen_bet_dataset.py --num-comps 2500 --seed 999 --out bet_bench.npz
python train_bet_value.py --train bet_train.npz --bench bet_bench.npz
python calibrate_bet_ramp.py --model bet_value_net.pt --hands 400000

# Simulator against exact EV
python mc_true_ev.py --bench bet_bench.npz --num-comps 150 --reps 20000
```

The video:

```bash
python make_video.py --hands 200000 --seed 42 --out blackjack_results.mp4
```

---

## Repository layout

| File | What it is |
|---|---|
| `cardCounting.py` | Environment: shoe, hands, Hi-Lo counter, round engine |
| `agents.py` | The four agents, strategy tables and network architectures |
| `optimal_policy.py` | Reference expectimax solver: exact EV of every action |
| `exact_ev.py` | Compiled exact EV of a round from the pre-deal composition |
| `simulate.py` | Single-seed run of all agents |
| `compare_integrated.py` | Multi-seed comparison with paired confidence intervals |
| `score_play.py` | Scores play policies against solver labels |
| `score_bet.py` | Scores betting signals against exact round EV |
| `mc_true_ev.py` | Cross-checks exact EV against the simulator |
| `make_video.py` | Renders the cumulative-profit video |
| `tests/` | Rules, payouts, strategy cells, both solvers, the information model |
| `ACCURACY_FINDINGS.md` | Full measurement record and the audit of the first version |

**Play models**

| File | What it is |
|---|---|
| `gen_optimal_dataset.py` | Parallel solver-labelled dataset builder |
| `train_supervised.py` | Distills a net onto exact solver EVs |
| `train_dqn.py` | QR-DQN trainer (warm start, n-step returns, resumable) |
| `dqn_agent_distilled.pt` | Solver-distilled play net (Agent 4) |
| `dqn_agent.pt` | 1M-episode RL net (Agent 3) |
| `optimal_dataset.npz`, `optimal_dataset_heldout.npz` | 30k training and 15k held-out labelled states |

**Betting models**

| File | What it is |
|---|---|
| `gen_bet_dataset.py` | Samples pre-deal compositions and labels them with exact EV |
| `train_bet_value.py` | Trains `BetValueNet` on exact EV |
| `calibrate_bet_ramp.py` | Fits the quantile ramp that matches the Hi-Lo bet distribution |
| `bet_value_net.pt` | Trained betting model with its ramp |
| `bet_train.npz`, `bet_bench.npz` | 10k training and 2.5k held-out exact-EV compositions |

---

## What I learned

- **Audit the information before believing the agent.**
  A network trained on outcomes will find any leak in its inputs.
  The right test deals the same visible cards with different hidden ones and requires identical behaviour.
- **When the oracle and the profit disagree, the simulator is a suspect.**
  The solver said the RL agent's plays were wrong while the bank balance said they were right.
  I explained the conflict away; the explanation was a second bug.
- **Check the baseline as hard as the model.**
  Most of the distilled network's first measured advantage came from errors in the "professional" strategy it was compared against.
- **Build the noise-free metric first.**
  Exact EV turned a question that 7 million hands barely resolve into one that 2,500 compositions settle.
- **Replicate before you write it down.**
  The first money estimate for the integrated agent halved on fresh seeds.
- **RL was the wrong tool for this part.**
  Where an exact solver exists, distilling it is faster, cheaper and more accurate than learning from rewards.
- **Hi-Lo is really good.**
  A perfect predictor of every round's EV beats it by about a tenth of a percent.

---

## Game rules summary

```
Tables           : 8 decks, dealer hits soft 17
Payouts          : Blackjack 3:2, double 1:1 on doubled stake, surrender forfeits half
Doubling         : On any first 2 cards, including after splits
Splitting        : Up to 4 hands; aces get exactly 1 card each and cannot be re-split
Surrender        : Late surrender, only the first action of an un-split hand
Peek             : Dealer checks for a natural on a ten or ace upcard before the player acts
Insurance        : Not modelled
Penetration      : About 84% (reshuffle after 350 of 416 cards)
Min/max bet      : $50 / $2,500 (1-50 unit spread)
```

## License

[MIT](LICENSE)
