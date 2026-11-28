# Repository Gotchas

## 2026-09-01: Configured checkout path was missing

The configured workspace path did not exist when repository work resumed.
A separate checkout existed under `Desktop/dev/GitHubNew`, but it contained untracked local environment and history files.
The verified fix was to create a clean worktree at the configured workspace path from `origin/main` and leave the separate checkout untouched.

## 2026-09-01: GitHub CLI authentication was expired

The GitHub CLI reported that the active account token was invalid.
Public repository data remained available through Git, so branch review and local verification could continue.
Publishing changes requires either working Git credentials or re-authentication with `gh auth login -h github.com`.

## 2026-09-01: Local smoke tests initially lacked dependencies

The restored worktree used the system Python installation, which did not have NumPy or PyTorch installed.
The smoke-test failures were import failures rather than failures in repository behavior.
The repository CI installs all declared dependencies under Python 3.11 before running the same smoke tests.

## 2026-09-01: Historical commits contain automated co-author trailers

Several commits already merged through pull requests 1 and 2 contain automated model co-author trailers.
Rewriting published history would be destructive, so those commits were left intact.
New commits must not add automated agent or model co-authors.

## 2026-11-27: The composition features leaked the dealer's hole card

On a ten or ace upcard the old environment dealt the hole card out of the shoe at the start of the round and built `card_distribution` from the cards left in the shoe.
The running count did not include the hole card, so the gap between the count and the composition identified it.
The RL network (Agent 3) learned to read it: holding hard 12-16 against a ten it stood or surrendered 81% of the time when the hole card was 2-6 and 39% of the time when it was a ten.
Swapping only the hidden card changed its action in 26.5% of decisions against a ten or ace.
With the leak closed its edge fell from +2.06% to -0.09% over 24 seeds of 100,000 hands.
The fix is that `card_distribution` is the composition of the unseen cards, which includes the face-down hole card.
`tests/test_env.py::test_features_do_not_depend_on_the_hole_card` and `tests/test_models.py::test_no_agent_can_read_the_hole_card` guard it.

## 2026-11-27: The Hi-Lo count skipped the hole card when the player busted

When the player busted or surrendered against a ten or ace, the dealer never played and the hole card was never added to the running count.
The kept count was wrong on 67% of hands and off by about one true-count unit in the last deck.
This handicapped the Hi-Lo counter and was the real cause of the "shoe flow" effect earlier versions of the README described.
The fix is that the hole card is always revealed and counted when a round settles.
`tests/test_env.py::test_running_count_always_matches_the_cards_gone` checks the invariant on every hand.

## 2026-11-27: Play indices overrode surrender, and soft hands stood after a hit

Three errors in the strategy tables made the Hi-Lo baseline weaker than a real counter.
The "stand on 16 v 10 at TC >= 0" family of index plays replaced a legal surrender with a stand.
The "double, else stand" fallback was applied to soft 13-17, which must hit when they can no longer double.
The hard 14 v 4/5/6 hit indices were set near -2 instead of their deep-negative values.
Together they were about 36% of the baseline's exact-EV loss, and about 80% of the distilled network's measured gain over it came from correcting them.
The fix is a separate surrender index table, a corrected fallback in `_legalize`, and corrected indices.
`tests/test_strategy.py` pins the affected cells.

## 2026-11-27: A fourth split was silently played as a hit

With four hands in play `can_split` stayed true, the policy asked to split, and the environment hit instead (for example hitting a pair of nines).
The fix is that the state's `can_split` is false once four hands are in play, so policies fall through to the hard-total play.

## 2026-11-27: The first solver validation figure was wrong

During the audit a one-off script reported the fresh-shoe optimal-play EV as -0.5175% and it was described as matching published figures.
That script passed the solver a composition that still contained the hole card while the old solver assumed it had been removed.
The compiled solver and the reference solver now agree to 1e-10 cell by cell and give -0.607% for these rules without re-splitting.
The lesson is to validate a solver against a second implementation, not against a remembered number.

## 2026-11-28: The audit harness wrote a results file into the repository

A scratch script changed directory into the checkout and then wrote `money.json` by relative path.
The file was moved out and the working tree left clean.
Scratch scripts should write to absolute paths outside the repository.

## 2026-11-28: A stale index lock blocks the main clone on mac16

`git pull --ff-only` in `~/dev/GitHubNew/BlackJack-Q-Learning-RL` failed with "Unable to create .git/index.lock: File exists".
The lock is an empty file dated Aug 9 and no git process is running, so it is left over from a crashed command.
It has not been fixed: deleting it was not authorized in that session, and the clone stays 18 commits behind `origin/main` until it is removed.
The fix, once approved, is to remove the lock file and run the pull again.
