Updated: 2026-11-28 on mac16
Branch: fix-hole-leak-and-baseline at 746cc46 plus this handoff commit, base main
Claim: none (released)   PR: #3 merged into main as 746cc46; this file arrives in a follow-up docs-only pull request

# Handoff: hole-card leak fix, exact-EV tooling, regenerated results

## Environment traps

- The main clone on mac16 (`~/dev/GitHubNew/BlackJack-Q-Learning-RL`) has a stale, empty `.git/index.lock` dated Aug 9 and is 18 commits behind `origin/main`.
Every git write there fails until the lock is removed.
Verify with `ls -la ~/dev/GitHubNew/BlackJack-Q-Learning-RL/.git/index.lock`.
It was left in place because deleting it was not authorized.
- `~/Documents/GitHub/BlackJack-Q-Learning-RL` is an old checkout on `readme-visual-refresh` at 680f352, which is the code with the hole-card leak.
Do not run evaluations from it.
- The system Python on mac16 lacks the dependencies.
The virtual environment used for this work lived in a session scratchpad and is temporary.
Recreate one with `uv venv --python 3.11 && uv pip install -r requirements-dev.txt`.
- `exact_ev.py` compiles numba kernels on first import, so the first call takes far longer than the roughly 0.7 s per composition that follows.
- Scratch scripts must write to absolute paths outside the checkout (see `docs/gotchas.md`, 2026-11-28).
- Never judge an agent on one seed.
On seed 42, used by `make_video.py`, the RL agent finishes ahead of the counter even though it loses over 72 seeds.

## Done and verified

- PR #3 is merged; `origin/main` is 746cc46 (observed with `git ls-remote`).
CI on the pull request passed in 1m20s (pytest plus the short agent comparison).
CI on the merge commit 746cc46 on `main` also completed with success (observed with `gh run list --branch main`).
- Simulator: the hole card is hidden from composition features and always counted; split aces take one card; splitting stops at four hands.
Observed: 117 tests pass locally and in CI, including hole-card regression tests.
- The speed commit (779d9ab) was bit-identical to the old environment on 30,000 seeded hands before the behaviour fixes landed.
- Strategy: separate surrender index table, corrected double fallback, corrected hard 14 v 4/5/6 indices.
- Solvers: `exact_ev.py` and `optimal_policy.py` agree to 1e-10 cell by cell; fresh-shoe EV is -0.607% without re-splitting.
Simulated minus exact EV is +0.022% (SE 0.067%) over 150 shoes.
- Every dataset and model was regenerated on the corrected environment, including a 1M-episode RL retrain.
- Money results, 72 seeds x 100,000 hands, identical shoes: flat -0.642%, Hi-Lo counter +1.201%, RL +0.808%, integrated +1.335%.
Integrated minus counter is +0.134% (95% CI +0.021 to +0.247); RL minus counter is -0.393% (95% CI -0.600 to -0.186).
The first 24 seeds gave +0.209% and a fresh 48 gave +0.097%, so only the pooled figure is reported.
- Play EV-loss on held-out states: basic 0.00144, index 0.00099, distilled hybrid 0.00085 at margin 0.05 and 0.00074 at 0.02, RL hybrid 0.00376.
- Betting: correlation with exact round EV is 0.9406 for Hi-Lo and 0.9994 for the net; edge at matched bets 1.791% against 1.891%, with perfect knowledge at 1.892%.
- README and `ACCURACY_FINDINGS.md` are rewritten around these numbers; the video and thumbnail are re-rendered.
- A LinkedIn post correcting the June 8 claim is scheduled for Mon Nov 30, 2026 at 6:15 PM Eastern on Luke's personal profile.
It was confirmed in LinkedIn's Scheduled tab by the agent that scheduled it.
Its package is in the personal LinkedIn workspace under `outputs/post-packages/blackjack-rl-audit/`, outside this repository.

## Not verified or in flight

- Nothing is in flight.
- The raw comparison outputs (`compare24.json`, `compare48.json`) and the audit harness were kept only in a session scratchpad and may be gone.
The pooled 72-seed table is reproducible from `compare_integrated.py`.
- The RL agent was trained once with one seed, so its -0.393% is one training run, not a distribution.
- Insurance is not modelled and both solvers ignore re-splits.
- The hybrid margin is still 0.05 although 0.02 scored better on held-out EV-loss; the choice was not re-tested on money results.

## Regression controls

- `python -m pytest -q` must report 117 passed.
- `python compare_integrated.py --hands 5000 --seeds 1 2 3 --workers 2` must run to completion (this is the CI smoke run; it is too short to rank agents).
- `tests/test_env.py` hole-card tests must keep passing: identical visible cards with different hole cards must give identical features and actions.
- `tests/test_solver.py` must keep the two solvers in agreement.

## Next step

Remove the stale lock and update the main clone on mac16, which needs Luke's go-ahead because it deletes a file:
`rm ~/dev/GitHubNew/BlackJack-Q-Learning-RL/.git/index.lock && git -C ~/dev/GitHubNew/BlackJack-Q-Learning-RL pull --ff-only`.

## Open questions

- Should the hybrid margin move from 0.05 to 0.02? It needs a paired money comparison on fresh seeds first.
- Is MIT the licence Luke wants? It was added as a default.
- Would several RL training seeds change the RL verdict? Untested.
- Ruled out: the old "RL beats the counter" result was not a real effect; it disappears when the hole card is hidden and the count is fixed.
- Ruled out: a better betting signal as a large source of edge; perfect round-EV knowledge adds only about +0.10% over Hi-Lo at matched bets.
