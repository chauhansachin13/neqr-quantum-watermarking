# Changelog

## 3.7.0

Dissertation Part-2, fifth piece: **an attack classifier that can say "I don't
know this one", measured under a protocol that can see its own failure.** The
published `51.6 %` flagged-as-unknown figure was produced three ways that
flattered it. Fixing the protocol first, and only then changing the method,
takes the flagged share to **`0.740` of unknown attacks at a matched 5 %
false-flag rate** and **`0.684` at the honestly calibrated one** — and publishes
how much of that is recognising distortions the model has seen something like.

- **New `qwm openset-benchmark`** ([`qwm/classifier/openset_eval.py`](qwm/classifier/openset_eval.py)):
  five folds, each splitting the 27 covers into **three disjoint groups** — one
  fits the model, a second sets the threshold, a third is scored. The
  calibration group is a contiguous quarter of the remainder rotated by the
  fold, so 21 of 27 covers take a turn and none does it more than twice. `6,156`
  images, `106 s` end to end on ten cores.
- **Three defects fixed in the published protocol**, each confirmed in the code
  before it was changed: unseen-attack images were drawn from *all* covers and
  scored against a cover-disjoint forest; the threshold was read off the test
  fold; and the whole cover-disjoint story rested on `next(sgkf.split(...))`.
  The old functions are **untouched** so every published number stays
  reproducible.
- **Cover-conditioned descriptors** ([`conditioned.py`](qwm/classifier/conditioned.py)):
  232-d. The 110 coordinates of `descriptors_v2` that describe the *picture* are
  dropped; a signed, bounded comparison against a pseudo-cover and two 8×8 grids
  take their place. Decomposed on the same folds, dropping the content
  coordinates is worth `+0.015` AUROC and adding the ratio and grid blocks
  `+0.023`, both 5/5 folds.
- **An explicit background class** ([`openset.py`](qwm/classifier/openset.py),
  [`surrogates.py`](qwm/classifier/surrogates.py)): a tenth "none of these"
  label trained on 12 surrogate families, weighted so the whole pool counts as
  one known class. The nine-way answer is still `argmax` over the known columns.
- **Measured against the published arm on the same folds**, all five folds
  favouring it on all three: AUROC `+0.070`, flagged share at the matched
  operating point `+0.315`, flagged share at the calibrated threshold `+0.193`.
  Closed-set accuracy goes `0.960 → 0.974`, and the mean false-flag rate over
  the nine known classes *falls* `0.110 → 0.062`.
- **The statistics are exact, and the earlier bootstrap CI was wrong.** An
  adversarial review caught it: a percentile bootstrap of a mean over five fold
  differences cannot contain zero once they share a sign, so an interval
  excluding zero read as a rejection at `α = 0.05` — precisely what five paired
  folds cannot earn. `cluster_bootstrap` now reports every per-fold difference,
  both sign counts, ties counted as ties, and an **exact** two-sided signed-rank
  p from enumerating all `2**n` sign patterns, with the floor computed from the
  non-zero differences the p actually uses. All three headline comparisons sit
  at the `0.0625` floor, which is above `0.05`.
- **How much of this is near-duplicate transfer is now measured, not assumed.**
  `check_disjoint()` compares names; new `surrogate_overlap()` compares pictures
  and reports, per reserved family, the surrogate that comes closest, sweeping
  the same parameter ranges the corpus draws from. Exactly three of the eight
  land closer to the attack than doing nothing does, on **every one of the 27
  covers**: `gaussian_blur` by `box_blur` (`+9.69 dB` mean, `+7.12` worst cover),
  `rescale` by `box_blur` (`+8.02`, `+4.93`) and `motion_blur` by `box_blur`
  (`+5.43`, `+3.69`). The other five sit at or below zero (`brightness` `−0.01`,
  `contrast_stretch` `−0.03`, `gamma_correction` `−0.05`, `speckle_noise`
  `−0.06`, `sharpen` `−0.24`). The split is exact:
  those three are precisely the three best detected (`0.922`-`0.939`) and the
  other five precisely the five least detected (`0.411`-`0.858`), with no
  overlap. The rank correlation across the eight is `0.67` on the
  mean margin and `0.60` on the worst cover (`spearman_rho`, computed by the
  command). It moved in two steps and in opposite directions: making the metric
  fair took the mean-margin figure from `0.70` to `0.76`, and the
  `contrast_stretch` no-op fix then took it to `0.67` — that fix alone accounts
  for the whole of the second move. Removing the three smoothing surrogates drops the flagged share
  `0.740 → 0.536`.
- **That metric was wrong three times, and all three versions' numbers are
  withdrawn.** Each fix reproduced the same sampling asymmetry one level down.
  **(1)** `margin_db` took the best PSNR over covers and subtracted the *mean*
  over covers, which hands a transform that does nothing about `+6 dB` on this
  pool purely because the best cover beats the average one — a floor that grows
  with the cover count, and that five of the eight published margins sat below.
  **(2)** The subtraction moved inside each cover, but the surrogate side became
  a max over `draws × draws` surrogate-reserved pairs against a baseline that
  was a max over `draws`. **(3)** Pairing removed that, leaving a max over
  `draws` surrogate draws against a baseline with *no pool at all* — the same
  `draws`-to-one ratio as the version it replaced, so margins still climbed with
  `draws`. Both sides are now plain means over their own draws, which credits
  the attacker with no parameter search; a "best over N tries" means nothing
  measured against a baseline given no tries. Two guards are needed and both are
  in the suite: the identity case catches version 1 and nothing else, because an
  identity surrogate's draws are byte-identical and every max over them
  collapses; versions 2 and 3 need a surrogate whose draws genuinely vary.
  Two further faults sat outside the formula, where no amount of
  re-deriving it would have found them, and both came out of mutation-testing
  the fix: recording only an **all-draws** no-op hid the partial case, where a
  cover's margin rested on one or two surviving draws while the row still
  reported the full cover count (`draws_dropped_as_no_ops` now reports it per
  cover); and `n_covers_above_zero` tested the **unrounded** per-cover margin
  where every other field rounds to 2 dp, so the identity case — landing 1 to 3
  ULP either side of zero, because the surrogate term means over a 2-D array
  while the baseline means over a 1-D one — counted `42` of `213` exact ties as
  wins. Four mutations of this code passed the whole suite before a test was
  written that inserts a no-op draw deliberately, among them filtering the
  surrogate side while leaving the baseline over every draw: the same sampling
  asymmetry again, one level further down.
  `mean_psnr_db` and `clean_vs_reserved_db` are means over the
  same covers so the three stay coherent; `draws` now varies the parameters
  (seven of the eight reserved families and nine of the twelve surrogates ignore
  `seed`, so every draw had been byte-identical); and the pool is the study's own
  27 covers rather than the first three.
- **The near-duplicate cover pair is disclosed, and the twin turns out not to be
  an ordinary cover.** `cover_similarity()` reports `cameraman` / `camera` at
  `r = +0.549` against `|r| ≤ 0.401` for every other pair. `drop_cover_control()`
  now drops **each of the 27 covers in turn**, which is the only way to say
  whether the twin is unusual, and it is: on all three headline metrics the twin
  sits above the median of that distribution (AUROC `0.0042` against a median
  `0.0016`, 18 of 25 ordinary covers shifting it less; matched flagged share
  `0.0383` against `0.0378`; deployed flagged share `0.0347` against `0.0322`,
  13 of 25 for both; the other half of the pair, `cameraman`, is quiet at
  `0.0027`/`0.0089`/`0.0061`, and both halves are excluded from the ordinary set,
  which is why it holds 25). It is never the worst — the largest shift any ordinary cover produces on each
  metric (three different covers: `immunohistochemistry`, `clock`, `chelsea`)
  shifts those three by `0.0119`, `0.1428` and `0.0818`. So the headline does not
  rest on the twin, but the earlier claim that the twin moves it *no more than*
  an ordinary cover was the stronger statement and is withdrawn: it rested on one
  control cover picked by a fixed index, which happened to be among the more
  disruptive of the 26, and quoted two of the three metrics while omitting the
  deployed one on which the twin's margin is widest.
- **Four results that went against the design they came from**, all reported:
  the cover-conditioned features do *not* transfer their threshold worse than
  the baseline; pruning the five surrogate families that duplicate a known class
  makes false alarms *worse* (`0.062 → 0.091`) and costs `0.010` AUROC, so they
  are kept; the 52 kept distortion coordinates are *more* cover-determined
  (η² `0.666`, chance floor `0.081`) than the 110 content coordinates dropped
  (`0.578`); and five folds cannot choose between the 232-d vector and the two
  180-d views containing a grid block (`keep_grid` `−0.005` AUROC at 3/5 folds,
  p = `0.8125`; `ratio_grid` `−0.0002` at 3/5, p = `1.0`), so the full vector
  ships because it is the superset, not because the data chose it.
- **Not wired into PhotoShield — and "it breaks on fold 0" is not the reason.**
  Calibration transfer fails on one cover group in five for *every* arm, and the
  kept gate fails worse there than the arm being withheld: on fold 0 `maxprob_v2`
  realises `0.380` against the new arm's `0.265`. It is not the worst of the five
  - `background_conditioned_pruned` realises `0.381` - so "fails hardest", which
  earlier versions of this entry claimed, is a superlative the data does not carry. That evidence does not discriminate between the gates and, as
  far as it goes, favours the arm being withheld; an earlier version of this entry
  offered it as a reason to keep the gate. What does hold back a release is that
  the advantage is concentrated on the three families a surrogate nearly
  reproduces, and that nothing here establishes a threshold rule surviving a cover
  group like fold 0 for either gate.
- **The provenance of the `51.6 %` it is measured against was wrong in three
  places.** That figure comes from `splits["random"]` — a stratified 80:20 split
  with all 20 covers in training, so no held-out cover at all — using the 137-d
  `descriptors`. Two of the three defects first listed against it (a
  cover-disjoint forest; one fold of five) belong to `splits["cover_disjoint"]`,
  a separate arm published at `24.9 %` / AUROC `0.789`. README, CHANGELOG and the
  module docstring all said otherwise and now agree with the code.
- **Clean images: the improvement is the features, not the background class.** On
  the identical 162-d vector the background class alone makes clean images *more*
  suspicious (`0.243 → 0.258`); the cover-conditioned features alone take them to
  `0.191`. An earlier version of this entry credited the background class, which
  is the opposite of what the study's own controlled isolation shows.
- **A real bug in the shipped server, found by this work's own CI.** A local
  attack picks a donor picture for the splice; the donor came from a download,
  with a *scikit-image* sample as the only fallback — so in the in-browser build,
  where scikit-image is absent, an unreachable mirror turned a splice into a
  `501 "needs install"`. It surfaced as a Windows CI failure while the mirror was
  returning `503`. The donor now falls back to a deterministic numpy-only
  pattern, and a new test blocks the network *and* empties the image cache to
  reproduce the `501` against the old code.
- **[`scripts/check.sh`](scripts/check.sh)** runs everything CI's `tests` job runs,
  in the same order. The security lint is a separate `ruff` invocation from the
  ordinary one and runs *before* the tests; running only the first locally let a
  commit fail every job on every platform on one `S112` with no test executed.
- **`scripts/check_reported_numbers.py`, run by `scripts/check.sh` and by CI.**
  Three times in this item a document asserted a figure no committed results file
  held, and each was caught by hand. The script builds 32 quoted strings out of
  the results files and asserts each appears in the write-up that quotes it,
  plus 12 structural claims (five folds per method, 4-of-5 and 5-of-5 sign
  counts, which fold inverts the cover-disjoint comparison, which three families
  clear zero on every cover) — a count the script now prints from the list rather
  than hard-coding, since the hard-coded one was already wrong by one. It catches a number drifting by `0.001`, a results
  value changing under unchanged prose, and the deletion of a claim — that last
  being how a check quietly stops checking anything.
- **Four more robustness fixes from the same review.** `cluster_bootstrap` now
  refuses per-family rows instead of silently keeping whichever family came last
  and returning a fold-shaped answer; `exact_signed_rank_p` refuses an `n` it
  cannot enumerate rather than being killed at `2**40`; the conditioning no longer
  *creates* a non-finite coordinate on a near-flat image, where the pseudo-cover
  is exactly constant and its shape moments are `0/0`; and the calibration
  rotation's in-code comment said "24 of 27" where the code, the committed splits
  and all three write-ups say 21.
- **68 tests** in [`tests/test_openset.py`](tests/test_openset.py). Sixteen of
  them exist because five rounds of adversarial review mutated this module and
  ran the suite: calibrating on the *test* knowns, feeding every arm one feature
  matrix, disabling each filter on the background class, deleting the tie
  handling in the exact p, dropping the background sample weights, reading only
  the first surrogate draw, removing the no-op-attack filter outright, keeping
  that filter but dropping its bookkeeping, filtering the surrogate side while
  leaving the baseline over every draw, and counting an exactly tied margin as a
  win all left earlier suites green. Every one of those mutations now fails a
  test by name. Two of them needed a test that *inserts* a no-op draw rather
  than one that reasons about the formula, which is why the fault survived the
  round that introduced the fix.
  The background-weighting test checks the weights the estimator is *handed*
  rather than how a forest responds to them: the first version asserted the
  response and measured 0.3231 against 0.3207 on one CI platform where this
  machine measured 0.0001 against 0.3207. How sklearn reacts to weights is
  sklearn'''s contract; what this module owes is handing over the right ones.

## 3.6.0

Dissertation Part-2, fourth piece: **what the scheme would cost on an
error-corrected machine.** [3.5.0](#350) and before measured what today's
hardware cannot do; this puts a checkable figure on the alternative, and the
figure is unremarkable — about **39,000 physical qubits for two minutes** to
protect one 256×256 photo at today's 10⁻³ error rate.

- **New `qwm ft`** ([`qwm/ft.py`](qwm/ft.py)): prices every block circuit in T
  gates, derives a surface-code distance against a 1 % failure budget for the
  whole job, and reports physical qubits and wall-clock time per circuit and
  per image. Results in
  [`results/ft/ft_resources.json`](results/ft/ft_resources.json); method,
  assumptions and omissions in the module docstring and README section 3b.
- **The multi-controlled-X price was wrong, and is now derived.** `2(n − 2)` of
  a ladder's Toffolis are exact compute/uncompute mirrors, so each may be a
  relative-phase Toffoli at 4 T rather than 7: the price is `8n − 9`, not
  `7(2n − 3)`. Qiskit's transpiler reaches exactly the same figure for 3 to 8
  controls when given the ladder's ancillas, which is how it is checked.
- **A claim this module used to make has been withdrawn.** An earlier draft said
  the transpiler's default would overstate these circuits by two orders of
  magnitude. It does not: multi-controlled X is 5 % of the T-count here and the
  default lands within 2 % of this module. The 1905-T blowup is real but needs a
  *bare* gate with no ancillas available. The dominant expansion is the
  relative-phase Toffoli (59 %), and what matters about it is the pairing.
- **Honest floors.** Magic state factories are not laid out, so qubit counts are
  a floor (1.5–10× published overheads → roughly 58,000–390,000); the runtime is
  a floor too, since the model distils nothing. Both are stated wherever a figure
  is. The classical path does the same job in 9.5 ms, measured, and the module
  says so.
- **Guards on the estimator** — a non-positive error rate, an image too small to
  hold a block, and unparseable `--physical-errors` / `--images` are refused
  instead of producing a confidently wrong number; the two reasons a distance can
  be missing (above threshold, or past the search limit) are told apart. The
  factory multiplier now enters the union bound, not just the reported total.


## 3.5.0

Dissertation Part-2, third piece, and the one the measurements pointed at: **the self-recovery
schemes were losing blocks to where their backup copies sat, not to how those copies were
coded.** Fixing that costs no payload bits at all and recovers most of the margin that
[3.4.0](#340)'s study said was available.

- **Partner blocks are now spread on purpose** ([`qwm/secure/keys.py`](qwm/secure/keys.py),
  `keyed_spread_partners`; `DualPartnerSelfRecoveringWatermark(..., layout="spread")`, the new
  default). A block's primary copy goes half a block-grid away in rows and its secondary half
  a grid away in columns, so one contiguous edit has to span half the image before it can
  destroy a block together with its own backup. Which block in that far row or column still
  comes from the key.

  That last point buys less than it looks, and the first draft of this entry overstated it.
  Embedding leaves the top six bits of every pixel untouched, so an attacker can re-encode
  the published image and match the codes a carrier holds against every block's own code:
  a review pinned the primary partner exactly for all 1024 blocks of two test images that
  way. The key hides the map from someone who has only the key-less description, not from
  someone holding the marked file. Placement is a robustness measure, not a secret.

  The old uniform derangement put a copy anywhere, including next door, so for an edit
  covering a fraction `f` of the image's **area** the chance that a block *and both its
  partners* fell inside it was about `f ** 2`. Measured on a 32 x 32 block grid, a square
  half the image wide covers `f` = 25 % of the area and orphans 6.3 % of the blocks it
  touches, against `f ** 2` = 6.25 %. (An earlier draft of this entry wrote the model over
  the *side* instead, where it is simply false: in side terms the rate is `s ** 4`.) Every
  "edited side" figure in the table below is a side -- a square of side 0.50 covers a
  quarter of the pixels.

| edited side | repaired, uniform partners | repaired, spread | gain | a backup survived, uniform | spread | headroom left |
|---|---|---|---|---|---|---|
| 20 % | 29.47 dB | **30.07 dB** | **+0.60 dB** | 99.7 % | **100.0 %** | 1.19 -> **0.59 dB** |
| 35 % | 25.97 dB | **27.59 dB** | **+1.62 dB** | 97.2 % | **100.0 %** | 2.07 -> **0.45 dB** |
| 50 % | 25.73 dB | **28.11 dB** | **+2.39 dB** | 91.8 % | **99.9 %** | 3.10 -> **0.71 dB** |
| 65 % | 24.24 dB | **25.40 dB** | **+1.15 dB** | 78.3 % | **88.2 %** | 5.11 -> **3.96 dB** |

  Coverage reaches 100 % for edits up to a third of the image, and the margin a better code
  could still add falls from 2.07 dB to 0.45 dB at that size. That is the measured answer to
  3.4.0's open question: the remaining loss was coverage, not code rate.

- **What it costs, including the case where it loses.** The `hb // 2` offset is public, and
  an attacker who knows it can shape an edit around it. Measured on a 32 x 32 grid over 24
  keys, with every shape covering the same quarter of the area -- a first draft of this
  table compared a quarter-area square against half-area bands, which flattered the result:

  | edit shape, all a quarter of the area | spread | uniform partners |
  |---|---|---|
  | one square | **0.0 %** | 6.3 % |
  | one 8-row band | **0.0 %** | 6.5 % |
  | two 4-row bands exactly 16 rows apart | 23.9 % | **5.9 %** |
  | 8 single rows, each paired with r + 16 | 23.9 % | **5.9 %** |

  So spreading wins outright against any ordinary edit -- a crop, a paste, a stripe -- and
  loses by a factor of **four** against an edit built around the offset, because every block
  of the first band keeps its primary copy in the second. At half the area the same
  comparison is 49.8 % against 24.7 %.

- **Denying recovery of one chosen block costs three blocks, in both layouts.** An earlier
  draft claimed 63 blocks for spread against "nearly everything" for uniform partners. Both
  halves were wrong, for the reason two bullets up: the map is readable from the published
  file, so an attacker blacks out the block and the two carriers it names and nothing more.
  Measured, for both layouts: three blocks, 192 pixels, target reported edited and left to
  the inpainter. Placement changes how an *accident* lands, not what a targeted attacker
  must spend. `layout="random"` takes the old trade and reproduces every earlier number
  bit for bit.

- **Scattered edits are unchanged**, and the changelog says so rather than quoting only the
  contiguous case: 5.9 % of blocks lose both copies either way. Nothing about placement can
  help when an edit is spread as thinly as the copies are.

- **The layout is part of what the tag signs** (`_domain` gains a `|spread` suffix;
  `random` keeps the 3.4.0 string, so photos protected before this release still verify
  byte for byte). This was wrong in the first draft, which left the layout out and claimed
  "a block's tag does not depend on where its copies live". The tag *value* does: which
  source block's code a carrier holds is fixed by the layout, and that code is inside the
  signed message. Both layouts of one cover therefore signed different messages under
  byte-identical tags, and a review lifted a block from one file into the other -- pixels
  changed, `verify` reporting nothing. Signing the layout closes that, and turns reading a
  file under the wrong layout into a loud failure (every block reported) rather than a
  silent repair from the wrong blocks, which measured 10.83 dB against 11.77 dB for leaving
  the edit alone. What does *not* depend on the layout is detection of an ordinary edit:
  `_check` recomputes the tag from the block's own bits and never consults the map, so every
  block of the targeted attack above is still reported as edited.

- **PhotoShield and the CLI keep reading 3.4.0 files.** The PNG side-car is now `v2` and
  records the layout; a `v1` file names none, so "check a saved photo" tries the old
  placement as well, and `qwm embed`/`qwm verify` take `--layout random`. Without this a
  photo protected by 3.4.0 verified clean and then repaired itself from the wrong blocks --
  reproduced end to end through the real endpoint before the fix.

- **Two faults an adversarial review of this very change found, both fixed here.** The first
  predates the change and affected the old layout too: at three blocks there are only two
  derangements, so `p1 == p2` outright for about half of all keys (measured 53 % on a 1 x 3
  grid), and *every* transposition of a 3-cycle creates a fixed point, so the swap-based
  repair could not separate them and silently returned the clashing pair. An image 8 pixels
  tall therefore stored both of a block's copies in one block, which made the whole secondary
  layer dead weight -- the opposite of what the function's docstring and this release's own
  test claimed. The repair now falls back to the other 3-cycle, which is the square of the
  first. The second: resolving a clash by swapping two of `p2`'s entries could drop a copy
  beside the host, so on a 13 x 3 grid 7 blocks of 39 could orphan one. Every entry of `p2`
  sits in its source block's far column, so the repair now swaps only *within* a column, which
  leaves every copy in its far column and moves only the row the key had chosen anyway.

- **The guarantee, stated as the smallest edit that can orphan a block.** With copies spread
  and the repair column-preserving, no rectangle smaller than about a quarter of the grid can
  cover a block together with both of its copies -- worst of 400 keys: 28.2 % on a 32 x 32
  grid, 31.6 % on 16 x 16, 50.5 % on 97 x 2, 35.9 % on 13 x 3. With uniform partners the same
  figure is 0.3 % to 5.7 %. The column-preserving repair is what lifts the narrow grids: before
  it, 13 x 3 sat at 17.9 % and 97 x 2 at 25.3 %, while 32 x 32 barely moved (26.6 % to 28.2 %).
  A draft of this entry put the pre-fix 32 x 32 figure at 4.3 %; that number does not
  reproduce and was wrong.

- **Two counting errors of its own, corrected.** The study reports over **seven** covers,
  not the eight first claimed: `default_image_set`'s parameter is an offline flag, not a
  count, so `default_image_set(args.count + 1)` always returned the same eight names and
  dropping the donor left seven whatever `--count` said. `--count` now means what it says,
  and `--images` is no longer silently truncated by it. The test count went from 233 to
  **261**, not the "19 new (247)" first published.

- `--layouts` is validated by argparse instead of dying in a traceback on a typo or writing
  an empty results file on an empty value, and `keyed_spread_partners` is exported.

- **The macOS one-click-start job is non-blocking.** GitHub failed to allocate it a runner in
  seven of its last eight runs -- no runner name, no steps, cancelled after exactly fifteen
  minutes, while the macOS *test* job on the same commit ran fine -- so CI was red for a queue
  the job never reached. macOS and Ubuntu run the same step here, so the launcher script is
  still exercised on every run and a real macOS failure still shows as a failed job.

## 3.4.0

Dissertation Part-2, second piece: a measured bound on what the self-recovery payload can
still gain, and a negative result that redirects the work.

The obvious next step for the recovery schemes was to code the hidden copies better -- the
dual-partner scheme spends 112 of each block's 128 payload bits on two compressed copies of
other blocks, so a better code should mean a better repair. This release measures how much
that could possibly be worth, and reports honestly that the proposal does not deliver it.

- **New study** (`qwm recovery-limit`). It runs the ordinary repair twice: once for real, and
  once with every tampered block repaired from the cover itself, which is a payload of
  unlimited rate. The gap between the two is the entire budget available to any better code,
  so a proposal promising more than the gap is wrong before it is written. Measured over
  seven 256 x 256 photographs, pooled over every changed pixel (the entry first said
  eight; `default_image_set`'s parameter is an offline flag, not a count, so the study
  always ran on the same list less the donor):

  | spliced side | left alone | repaired | perfect payload | a better code could add at most | a backup survived |
  |---|---|---|---|---|---|
  | 20 % | 12.47 dB | 29.47 dB | 30.66 dB | **1.19 dB** | 99.7 % |
  | 35 % | 11.30 dB | 25.97 dB | 28.04 dB | **2.07 dB** | 97.2 % |
  | 50 % | 10.74 dB | 25.73 dB | 28.82 dB | **3.10 dB** | 91.8 % |

  The repair is worth about 17 dB over doing nothing, and at a fifth of the image a perfect
  payload would add only 1.19 dB more. The headroom grows with the size of the edit, not
  because the code gets worse but because more blocks lose *both* their partners and fall
  through to inpainting: a backup survives for 99.7 % of changed blocks at a fifth of the
  image and 91.8 % at half of it. **The payoff is in coverage, not in code rate.**

- **A negative result, reported rather than buried.** A three-level Haar code was built and
  measured against the shipped quadrant-wise code, on the recommendation of an adversarial
  review of the Part-2 design. It decorrelates the four quadrant averages, which the shipped
  code sends independently, and on the block-code metric it looks much better: 44.81 dB
  against 37.74 dB for the same 2 x 2 sub-mean target. End to end it is **worse**, and it was
  reverted. At equal bits the extra Haar level buys nothing: 27.79 dB against the shipped
  27.96 dB at 68 bits, and 28.29 dB at 86 bits against 28.36 dB for the quadrant code at 88.
  The review's recommended 86/26 split loses at every tamper size tried -- 27.16 dB against
  27.76 dB at a fifth of the image -- because funding the base layer starves the backup layer,
  and a crude 4 x 4 backup beats an accurate 2 x 2 one once the reconstruction upsamples it.
  The review predicted +0.518 dB; the measurement says it does not reproduce.

- 2 new tests (233 in all).

## 3.3.0

The first piece of Dissertation Part-2: a watermark that survives an innocent JPEG save and
still finds a real edit. This closes the limitation the project's own report states, that the
watermark "cannot prove who owns an image after the image has been compressed or filtered".

- **New semi-fragile keyed scheme** ([`qwm/robust.py`](qwm/robust.py), `SemiFragileWatermark`,
  `qwm embed --mode semifragile`). Each 16 x 16 cell (a 2 x 2 group of 8 x 8 blocks) carries a
  keyed tag of its own coarse content, written into mid-frequency DCT coefficients by dithered
  quantisation index modulation. Verification stays blind: the key and the nonce are enough.
  - It keeps the project's security argument rather than inventing a new one: the tag is the
    existing `ToeplitzMAC` over a SHAKE-256 keystream. The four blocks of a cell share one tag,
    so eight carriers per block give a **32-bit tag** and a forgery bound of `2 ** -32`, and
    changing any single block breaks its cell.
  - The dither comes from the key as well. Without it the decision boundary can land exactly
    on JPEG's own reconstruction grid, which produced a stubborn ~11 % error floor at some
    step sizes during development; with it the floor disappears at every step.
- **Measured** (`qwm robust-study`, six 256 x 256 photographs, `results/robust/semifragile.json`):

  | carrier bits per block | cell tag | picture quality | innocent JPEG Q95 | Q90 | Q85 | Q75 | a spliced cell caught |
  |---|---|---|---|---|---|---|---|
  | 2 | `2^-8`  | 40.57 dB | 0.00 % | 0.00 % | 0.26 % | 0.59 % | 100 % |
  | 4 | `2^-16` | 38.95 dB | 0.00 % | 0.07 % | 0.20 % | 0.85 % | 100 % |
  | 8 | `2^-32` | 34.77 dB | 0.20 % | 0.59 % | 1.24 % | 2.73 % | 100 % |

  Written text is caught in 94 % of the cells it touches and an erased region in 100 %.
  For comparison, the existing fragile keyed scheme loses 31.5 % of its blocks at JPEG quality
  100 and 98.9 % at quality 95, so it cannot be checked at all after any lossy save.
- **The two knobs are measured, not guessed.** `bits_per_block` sets the strength of the cell
  tag, `delta` sets how hard a JPEG save the mark survives, and `recommended_delta()` picks a
  step from the JPEG quantisation table for the carriers that are actually used.
- **Saturated blocks are handled, and the residue is reported.** A block of pure black or white
  cannot hold a coefficient, because storing the block as 8-bit pixels clips it back. A trial
  embedding finds exactly those blocks and gives them a few levels of headroom, and the
  embedding then repeats until they read back correctly. That brings `astronaut`, 13 % of whose
  pixels are the pure black of space, down to the same zero false alarms as the other
  photographs. `SemiFragileWatermark.unsettled_blocks` reports anything still unsettled.
- **One opening is documented and measured, not hidden.** The verifier reads 18 of each
  block's 64 coefficients, so someone who knows the scheme but not the key can edit a block
  and put those 18 back; only 3 % of such cells are reported. Because the 18 are the block's
  low frequencies, the forgery stays 24.0 dB from the protected image where a free splice
  reaches 12.8 dB, and a test pins that figure. The fragile schemes do not have this opening,
  because they authenticate every bit of every pixel; it is the price of tolerating JPEG.
- Colour images are supported, as in the other keyed schemes; a cell fails if it fails in any channel.
- `qwm robust-study` reproduces the table above. New CLI options `--bits-per-block`, `--delta`
  and `--design-quality`.
- Stays on the light path: `qwm/robust.py` needs NumPy alone, so it works in the browser build.
- **CI no longer depends on a third-party mirror being up.** The classic test images are
  downloaded from a public mirror that is occasionally busy; it answered `503 Backend.max_conn
  reached` during this work and turned the build red for a reason that had nothing to do with
  the project. A test that only needs a picture now skips when the mirror is unreachable
  (`tests/conftest.py::standard_image`), and the new tests use an image that ships with
  scikit-image, so the whole suite passes with the outside network blocked.
- 10 new tests (229 in all), coverage 87.9 %.

## 3.2.0

PhotoShield now runs anywhere: in the browser with nothing to install, and on Windows, macOS and Linux with one double-click.

- **Live demo: https://chauhansachin13.github.io/neqr-quantum-watermarking/** The same page and the same Python package, without a server. The package is loaded into the page with Pyodide ([`site/worker.js`](site/worker.js)) and answers what the installed app sends to `/api/...`. A photo that is protected or checked there never leaves the browser. Protect, edit, check, repair, the AI guess and the assistant work; the research tab says that it needs the installed app, because it runs Qiskit circuits.
- **One dispatcher for both builds.** `handle_api()` in [`qwm/web/server.py`](qwm/web/server.py) answers every `/api/...` call; the HTTP handler and the server-free bridge ([`qwm/web/browser.py`](qwm/web/browser.py)) both call it, so the installed app and the live demo cannot drift apart. A missing library is reported in plain words (`501` for the research tools, `503` while the AI part is still loading) instead of a stack trace.
- **Start files.** `run_photoshield.bat` (Windows), `run_photoshield.command` (macOS) and `run_photoshield.sh` (Linux) set the app up on the first run and start it. The README has a *Run it* section with the three ways to start.
- **The main path no longer imports Qiskit.** Protecting and checking a photo needs only numpy and OpenCV:
  - the integer arithmetic of the adder and subtractor moved to [`qwm/arith.py`](qwm/arith.py) (the gate classes still offer it as `ReverseParallelAdder.add` and so on);
  - SSIM is computed with OpenCV and equals `skimage.metrics.structural_similarity` to 1e-9 (tested on grey, colour and flat inputs);
  - `qwm.metrics` and `qwm.classifier` load their heavy parts on first use; matplotlib and the assistant are loaded when they are needed.
  A test runs protect, edit, repair and check with Qiskit, scikit-learn, scipy, scikit-image, matplotlib, pandas and Pillow blocked. The app also starts faster: the server module imports in 0.2 s.
- **Classifier of the demo.** [`scripts/browser_check.mjs`](scripts/browser_check.mjs) runs the built site under Node with the same Pyodide as the page, trains the attack classifier there (540 pictures, about 10 s) and adds it to the site, so the page loads a model that is guaranteed to fit its scikit-learn.
- **CI on three systems.** Tests run on Linux (Python 3.10, 3.12, 3.13), Windows and macOS; the start files are run on all three; the live demo is built and run on every push. Two new workflows: [`pages.yml`](.github/workflows/pages.yml) publishes the demo, [`release.yml`](.github/workflows/release.yml) turns a tag into a GitHub release with the wheel.
- Sample photos: `qwm.data.install_image()` keeps an image that arrives as bytes, `available_offline()` says whether an image loads without the network, and a ready-made copy of a scikit-image sample is used before scikit-image is asked.
- A photo can be pasted with Ctrl+V on the first page and on *Check a photo*.
- The assistant answers "how do I run this on Windows?" and "can I try it without installing?".
- Fixed: `qwm run` asked for the SSIM of a flat list of pixels; it now asks for the PSNR it prints.
- 8 new tests (219 in all), coverage 88 %.

## 3.1.0

PhotoShield becomes an upload-first web app that is easy to use on a desktop browser.

- **One upload box on the first page.** A photo is protected as soon as it is chosen or dropped, and a row of sample photos (objects and scenery) is offered for people who have none at hand. The page then leads through four steps: choose a photo, photo is protected, try to edit it, check and repair.
- **Edit like an attacker.** Six one-click local edits (erase, paste, write text, copy a part, blur, paste that keeps the hidden bits), six whole-photo changes, a choice of edit size, and free drawing with the mouse. Edits now add up (`"stack": true` on `POST /api/attack`) until *Remove all edits* is pressed.
- **Results in plain words.** One sentence says what was found; the checked photo, the edit map and the repaired photo stand side by side; the classifier's guess is shown with its confidence. A change to the whole photo and a photo that does not match its password get their own explanations.
- **Check a photo** (`POST /api/check`): a protected photo that was saved earlier is checked with the password alone. The photo ID and the mode travel inside the PNG as a text chunk and the ID is also in the file name (`photoshield_<id>.png`); the mode is found by trying the keyed schemes when the chunk is gone.
- **Sample photos** (`GET /api/sample/<name>.png`, `samples` in `/api/meta`): thumbnails of the photos that can be loaded without the network.
- **Other pages**: *How it works* (six steps and the animation, whose captions no longer assume the Airplane photo), *Ask a question* (the assistant) and *For researchers* (all seven modes, block inspector, noise test, paper checks).
- **Look**: white cards on light grey, one accent colour, the system font and one line-icon set. The dark theme, the hero section and the decorative animations of the old page are gone.
- Local edits fall back to a bundled donor photo when the standard test images are not downloaded.
- 9 new tests (211 in all).

## 3.0.2

- **Beginner-Friendly Studio & Interactive Animation (`Show Inside Working`)**:
  - Added `Show Inside Working` ([`inside.js`](qwm/web/static/inside.js), `#inside-view`): a 6-chapter, 60fps canvas animation built around live image pixels & `/api/block` circuits illustrating NEQR superposition (`Eq. 1`), reversible watermark generation (`RPA -> Sum -> D4 -> XOR`), embedding + `v3` OPAP coset shift (`Table 3`), blind Toeplitz MAC + dual-partner `8×8` recovery links, 15-qubit Grover tamper search + partner healing, and exact unitary inverse `U†` (`Eqs. 12–16`) + 162-d AI forensics.
  - Simplified the web UI copy into a plain-English 3-step studio (`1 · Protect`, `2 · Break`, `3 · Spot & Heal`) with 3 beginner mode cards upfront while keeping all 7 research algorithms and Qiskit/NISQ tables accessible inside expandable sections.
- **Bash 3.2 Reproducibility Fix**: fixed `RUN_ARG[@]: unbound variable` / empty-array expansion under `set -u` in `scripts/reproduce_all.sh`.

## 3.0.1

Paper-fidelity, workflow simplicity, and Bento UI polish:
- **Unitary inverse & paper completeness**: `WatermarkEmbeddingCircuit.verify_unitary_inverse()` verifies `U† |W> = |C> ⊗ |Wb>` (Eqs. 12–16), `measure_all_families()` compares Table 21 `v1` against `v2 Lean`/`Keyed` and `v3 Shallow CLA` circuits (`qwm resources`), `qwm.data` supports paper image aliases (`House1`, `Flower`, etc.) plus native-size RGB preservation, and `notebooks/walkthrough.ipynb` adds v2/v3 sections.
- **Simple CLI & offline pipeline**: added `qwm run` (one-command 4-part walkthrough), `qwm ui` alias for `qwm serve`, `--mode lsb/opap --reference` in `qwm verify`, RGB + native-resolution support on local files in `qwm embed`, and `OFFLINE=1` mode in `scripts/reproduce_all.sh`.
- **Dashboard (`qwm ui`)**: compact 2-column scheme selector, viewport-anchored 1-Click `Run Full Demo`, and a dedicated `Paper Tables` view (`GET /api/paper`) displaying Table 21 vs v2/v3, 2-bpp PSNR limits, Table 9 consistency, and FRQI vs NEQR Table 11.
- **Security, SDLC & Release (`3.0.1`)**: hardened HTTP `POST` `Content-Length`/JSON-object validation and HTTPS-only dataset downloads, added `GET /api/health` readiness endpoint, containerized deployment (`Dockerfile` / `.dockerignore`), CI security + coverage + wheel checks, and governance docs (`docs/SDLC.md`, `SECURITY.md`, `CONTRIBUTING.md`).

## 3.0.0

Addresses the remaining classical-simulation and NISQ depth limitations beyond
v2 while remaining 100% backward-compatible with v1 and v2 APIs.

### Added
- **True NEQR superposition & Grover tamper search**
  (`qwm.circuits.superposition`, `qwm superposition`):
  - `neqr_ppb_superposition_circuit` / `run_neqr_ppb_superposition`: coherent
    coordinate superposition over all pixels of a `2^h x 2^w` image verified
    with exact `Statevector` simulation (13–17 qubits, clean ancilla probability
    1.000000).
  - `neqr_tamper_oracle_circuit` / `run_grover_tamper_search`: blind PPB and
    reference tamper phase oracle + Grover amplitude amplification on NEQR
    coordinate registers (locates a single tampered pixel in a 4×4 patch in
    3 iterations with `0.9613` probability mass / `15.38×` gain).
  - `block_neqr_superposition_circuit`, `run_block_neqr_superposition`, and
    `block_neqr_blind_verify`: uniform multi-block NEQR superposition (`46–47`
    qubits) verified across all blocks simultaneously via Aer MPS (`1.0000`
    shot accuracy matching classical verification).
- **Log-depth Carry-Lookahead (Brent-Kung CLA) circuits** (`qwm.circuits.shallow`):
  - `cla_adder` / `append_cla` (`O(log n)` carry tree, proved unitary-equivalent
    with `Operator` for `n=1..3`, superposition phase exact for `n=4`, and
    exhaustively verified with carry-in and relative-phase Toffolis).
  - `ShallowGenerationCircuit` (69 qubits unmasked / depth `485` vs `888` Lean),
    `ShallowKeyedEmbeddingCircuit` (59 qubits / depth `382` vs `718`), and
    `ShallowBlindVerificationCircuit` (60 qubits / depth `530` vs `866`).
- **T1/T2 ALAP-scheduled idle thermal decoherence study** (`qwm.nisq`,
  `qwm nisq --shallow --thermal`, `qwm.studies.thermal_nisq_study`): compiles to
  native durations and pads idle delays with `ALAPScheduleAnalysis` +
  `PadDelay` + `RelaxationNoisePass` to quantify the wall-duration vs
  gate-count / width tradeoff.
- **OPAP & distortion-optimal keyed blind embedding**:
  - Base `mode="opap"` (`qwm.watermark.embed_image(..., mode="opap")`): Chan-Cheng
    OPAP raises mean PSNR over standard test covers from `44.08 dB` (`lsb`) to
    `46.39 dB` (`SSIM 0.99342`) with zero extraction loss.
  - `SecureWatermark(..., optimize=True)` / `mode="keyed-opt"`: searches 81
    MSB coset shifts `{-4, 0, +4}^4` per 2×2 block to achieve `46.37 dB` mean
    PSNR (`SSIM 0.99329`, MSE `1.499`) with zero receiver changes.
- **Dual-partner 8×8 self-recovery** (`qwm.secure.DualPartnerSelfRecoveringWatermark`,
  `mode="recovery-dual"`, plus `"bicubic"` reconstruction on
  `SelfRecoveringWatermark`): 128 LSB slots (2 bpp) partitioned into 68-bit
  primary companded-Haar quadrant codes, 44-bit disjoint secondary codes, and
  16-bit Toeplitz MAC (`2^-16` forgery probability), maintaining `99.9 %`
  code-restoration at 20 % tampering and `97.7 %` at 40 % tampering.
- **162-d multi-domain forensic descriptors + open-set gate** (`descriptors_v2`,
  `CalibratedOpenSetDetector`): extends the 137-d descriptors with 2D-DCT sub-band
  energy ratios, gradient anisotropy, multiplicative dark/bright noise floor,
  unsharp overshoot, histogram zero-gaps, and bit-plane lag-2 correlations;
  cover-disjoint RF accuracy improves from `97.64 %` to `99.21 %`. (This entry
  also claimed open-set AUROC `0.884 → 0.930` and rejection `34.4 % → 56.6 %`;
  those are withdrawn — see item 5 of `docs/IMPROVEMENTS.md`. Measured, the 162-d
  vector gives `0.964` / `88.4 %` on the random split and `0.890 ± 0.064` /
  `51.1 % ± 30.2` over all five cover-disjoint folds, against the 137-d vector's
  `0.922` / `51.6 %` and `0.808 ± 0.075` / `32.8 % ± 20.6`. The direction holds
  on both splits — 5 of 5 folds on AUROC, 4 of 5 on the flagged share — but
  neither published figure is one this codebase produces.)
- **Upgraded interactive web demo & CLI**: `qwm serve` now supports all 7 schemes,
  PNG downloads, OOD confidence flagging, shallow CLA + NEQR superposition
  readouts, and live `POST /api/nisq_block` T1/T2 noise simulation.

## 2.0.0

Extends the reproduction with the reference design's own future-work items.
Details and derivations are in [docs/IMPROVEMENTS.md](docs/IMPROVEMENTS.md).

### Added
- **Keyed blind authentication** (`qwm.secure.SecureWatermark`). The tag is
  the base content code of the MSB plane XOR a one-time Toeplitz MAC (keyed by
  SHAKE-256), embedded in the two LSBs. Verification needs only the key and
  nonce. Untouched blocks never fail; a forged block passes with probability
  2^-8. Grayscale and colour images are supported.
- **Self-recovery** (`qwm.secure.SelfRecoveringWatermark`). 4×4 blocks carry
  20 recovery bits for a keyed partner block (the 5-bit RPA + D4 averages) and
  a 12-bit MAC. Failed blocks are rebuilt by sub-block interpolation, with an
  inpainting fallback.
- **Lean circuits** (`qwm.circuits.lean`). The block circuits now need 44 / 40 /
  41 qubits instead of 354 / 400 / 400. They use Cuccaro adders, pixel position
  bits from half an adder, rounding as a carry-in, D4 as a relabelling of
  wires, Bennett uncomputation and relative-phase Toffolis (unitary
  equivalence is tested).
- **Keyed circuits** (`qwm.circuits.secure`): 44-qubit embedding and 45-qubit
  blind verification, checked against the classical scheme.
- **NISQ study** (`qwm nisq`, `qwm.nisq`): compilation to all-to-all and
  heavy-hex connectivity, depolarising noise, Qiskit Aer matrix-product-state
  simulation, and error thresholds.
- **Tamper study** (`qwm tamper-study`, `qwm.tamper`): seven local
  manipulations, including an LSB-preserving splice and a re-embedding
  forgery; block-level TPR / FPR / F1 / IoU; recovery PSNR; wrong-key pass
  rates.
- **Classifier benchmark** (`qwm classifier-benchmark`): cover-disjoint split,
  six baselines with exact McNemar tests, open-set detection of eight unseen
  attacks, and named descriptor importances.
- **Consistency checks** (`qwm paper-checks`): Fuchs–van de Graaf check of
  Table 9 (6 of 16 rows fail) and PSNR bounds at 2 bpp.
- **Interactive web demo** (`qwm serve`): standard-library HTTP server plus a
  single-page app covering embed, attack (paint / local / global), verify and
  repair, identify the attack, and per-block circuits.
- CLI commands `verify`, `tamper-study`, `nisq`, `classifier-benchmark`,
  `paper-checks` and `serve`; `embed --mode keyed|recovery`.
- Tests for every new module and the web endpoints, and new CI smoke steps.

### Changed
- `build_dataset` now records which cover image each sample came from
  (`AttackDataset.groups`). Its random stream is unchanged, so v1 results
  reproduce bit for bit.
- The basis-state simulator and resource counter understand `rccx`.

## 1.0.0

- Reproduction of the reference design: NEQR, the RPA/RPS/D4/QE modules,
  watermark generation, embedding and extraction (classical and Qiskit),
  image and quantum-state metrics, eight attacks, the Random Forest attack
  classifier, resource analysis, CLI, tests and CI.
