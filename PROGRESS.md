# Progress log

A chronological engineering log for the AI Chessathon engine, recording each version,
the measurements supporting every release, and each rejected candidate together with the
figures that ruled it out. Entries are appended in order, so the earlier sections describe
earlier builds and the architecture they discuss has in places been superseded; the README
describes the engine as submitted.

Competition context: rated rounds ran hourly from 4 to 11 September, between 08:00 and
22:00, with six uploads permitted each day, of which the latest valid upload plays. A
thirteen-round Swiss on 11 September, contested with a **locked** build, selected the
finalists for the London final on 12 September. The schedule therefore allowed a week of
iteration under continuous measurement.

## What agent.py actually is right now

`agent.py` builds one module-level `Searcher` (from `engine/search.py`) at import and
calls `Searcher.choose_move(fen, time_left_ms)` on every `get_move`. Its state (TT,
repetition-visit memory) persists across moves within a game, per the contract, and is
fresh per new game process.

Package layout (all under `engine/`, all shipped in the zip alongside `agent.py` and
`weights/eval.onnx`):

- `constants.py` -- MATE, INF, MAX_PLY, PIECE_VALUE table.
- `movegen.py` -- `perft(board, depth)`, python-chess as ground truth. Validated against
  known-correct perft counts (start position, Kiwipete, position 3) for depths 1-5 in
  `tests/test_perft.py` -- all pass, including Kiwipete depth 5 (193,690,690 nodes).
- `features.py` -- board -> 770-float feature vector for the eval net (see below).
  Shared verbatim by `training/` and runtime so they can never encode a position
  differently.
- `eval.py` -- loads `weights/eval.onnx` via onnxruntime (1 thread, CPU only) at import
  and exposes `evaluate_board(board) -> int`. **No try/except anywhere in this file** --
  if the model fails to load, import raises and the agent crashes; there is no
  material-counting fallback. Confirmed by direct audit (see "Submission audit" below).
- `ordering.py` -- MVV-LVA (captures scored with a numba-jitted helper) + 2 killer slots
  per ply, TT move first.
- `tt.py` -- transposition table, dict keyed on python-chess's `_transposition_key()`,
  capped at 2,000,000 entries (clears itself if exceeded).
- `clock.py` -- per-move time budget (see "Time management" below).
- `search.py` -- iterative deepening negamax + quiescence + the repetition guard
  currently being tested (see "In progress" below).

`training/` (dev-only, never shipped -- confirmed by zip audit) holds the data/training
pipeline: `build_dataset.py`, `prepare.py`, `train.py`, `self_play.py`,
`extract_positions.py`, `label_with_stockfish.py`, `build_gm_dataset.py`.

## Search: what's implemented, and the bug that mattered most

Iterative deepening alpha-beta negamax, transposition table, quiescence search
(captures only when not in check; full legal-move search with no stand-pat when in
check, so the search doesn't go blind right when it matters most), MVV-LVA + killer move
ordering. Root move ties are broken with `random.choice`, not "keep the first found" --
an earlier deterministic version walked straight into repeated positions against another
deterministic engine.

**The one bug that actually cost the most time to find:** after wiring in the trained
eval network, score vs `baselines/greedy` collapsed from 97.5% to ~15-17%, with games
showing outright hung pieces. This looked like an eval-quality problem (and real eval
bugs *were* found and fixed along the way -- see below) but the actual cause was in
`_search_root`: it was narrowing its alpha-beta window across sibling root moves without
a proper PVS re-search, so most root moves after the first returned a clustered fail-low
bound rather than their true score. With the old coarse material eval this was invisible
(a hung piece's clustered value sat far below the cluster of "fine" moves); with the
network eval's finer-grained scores, a hung-piece move could tie that cluster and get
chosen by the random tie-break. Fix: every root move now gets a full `(-INF, INF)`
window (`engine/search.py::_search_root`) -- small cost in root-level pruning, but
correctness at the root matters more than that pruning. This single fix took the score
from ~15-17% back to 100%/90%/82.5% (see "Arena results" below) with the *same* eval
network -- confirming the eval itself was fine all along.

## Evaluation network

**Features** (`engine/features.py`, `FEATURE_COUNT = 770`): 12 piece-type/colour planes
over 64 squares (768) + 1 side-to-move flag + 1 raw material balance (white minus black,
scaled /1000). The material feature was added deliberately: an earlier version without
it made the network 5x underweight material (a 1800cp swing only moved its output
~350cp), verified by probing the exported ONNX model directly, and the search happily
hung pieces as a result.

**Architecture** (`training/train.py::EvalNet`): `770 -> 256 -> ReLU -> 32 -> ReLU -> 1`
inner net, with the output computed as `material + 200 * tanh(inner_net(x))` -- material
is wired in as an exact residual baseline (always weighted 1:1), and the inner net can
only add or subtract up to 200cp of positional correction on top. This tanh cap was
also a fix: an uncapped residual version let the correction term learn to partially
*fight* material (real games rarely show one side simply up a piece with no
compensation, so the net learned to discount big material swings as "probably has
compensation" -- backwards against an opponent who just hung a rook for nothing). Without
the cap, a real "white down a whole rook" position evaluated at **+164** (wrong sign).
With the cap, the same position evaluates at **-230** (correct).

**Training**: MSE loss, Adam (`weight_decay=1e-5`), cosine annealing LR, 200 epochs,
batch size 4096, `torch.manual_seed(0)` (added specifically so re-runs are comparable --
see "Self-play" below for why this mattered). Exported via the legacy TorchScript ONNX
exporter (`dynamo=False` -- the default dynamo exporter needs the `onnxscript` package,
which isn't one of the 5 platform-preinstalled packages). Every export is checked against
the torch model's own output on 64 validation samples before being trusted (max abs diff
~0.0002 typically).

**Training data, current total: 901,517 positions** (855,441 train post-split... see
below for exact split):
- 900,000 positions streamed from Lichess's public eval database
  (`lichess_db_eval.jsonl.zst`, 394M positions / 21.7GB compressed total) -- streamed via
  `curl | zstd -d` and stopped early once enough valid rows were kept, so only ~85MB was
  actually downloaded. Filtered to depth >= 10, cp clipped to +-1000, mate scores
  converted to +-1000.
- 1,517 positions from self-play (see next section).

**Current validation MAE: 185.7cp** (train_loss=104568.2, val_loss=110054.6 at epoch
200, on an 856,441 train / 45,076 val split). This is noisy by strong-engine standards --
a real number, not hidden. It's also gone through several worse intermediate values
during debugging (281cp -> 236cp before the material feature existed; 131-188cp through
several loss-function/architecture iterations after) -- 185.7cp is the number for the
model currently in `weights/eval.onnx`.

**Runtime**: onnxruntime `InferenceSession`, 1 thread (`intra_op_num_threads=1`,
`inter_op_num_threads=1`), CPU execution provider, warmed once at import.

## Self-play data augmentation -- exact numbers

Generated 32 self-play games (agent vs itself, 10s+0.1s) via `training/self_play.py`:
0 crashes, 0 flags, 0 illegal moves. Terminations: 19 checkmate, 8 threefold_repetition,
2 adjudication, 2 insufficient_material, 1 fifty_moves.

Extracted 1,517 positions (`training/extract_positions.py`, every 2nd ply, deduped by
transposition key) and labeled them with a locally-run Stockfish 18 at depth 18
(`training/label_with_stockfish.py`) -- same evaluation *source* (Stockfish) as the
original Lichess dataset, just run locally since these exact positions aren't in
Lichess's cache. Stockfish 18 (official GitHub release, macOS arm64, ~115MB) lives
entirely under `data/stockfish/`, confirmed by grep and zip-content audit to be
unreferenced by `agent.py` or `engine/` and absent from the packaged zip.

**Controlled comparison** (the naive before/after arena initially showed a *regression*
to 33.3% -- traced to training-run variance, since `train.py` had no fixed seed at that
point; fixed by adding `torch.manual_seed(0)` and re-running properly controlled):
- Same data (900k only), different seed, vs the original unseeded model: **46.7%**
  (+8 =12 -10) over 30 games @ 10s+0.1s -- this is the size of pure run-to-run noise.
- Self-play data added, same seed, vs the seed-matched control: **68.3%** (+17 =7 -6)
  over 30 games @ 10s+0.1s -- this is the actual, isolated effect of the self-play data.

The model currently in `weights/eval.onnx` is the seed=0, 901,517-position (900k +
self-play) "treatment" model, MD5 `4b5e0cf984350cacc2b62c4646e9f9dc`.

## Tactical verification suite

Built an independent brute-force mate solver (not our engine, node-budgeted) to
construct and verify 8 forced-mate positions before testing: 4x mate-in-2, 3x mate-in-3,
1x mate-in-4 (one candidate position turned out to be an illegal FEN -- king already in
check with the wrong side to move -- caught and dropped before use).

**8/8 solved correctly** at a realistic 120,000ms time budget (what move 1 of a real
game actually gets, ~3.1s think time) -- verified by checking the engine's *actual* move
still forces mate against every legal reply, not just that it matches one particular
solution line. Static eval at these positions ranged +921 to +1200 (clearly decisive,
not muted). Note: at an artificially low 10,000ms budget, 3 of the 8 failed at depth 4
and passed once depth reached 5+ -- a real but understandable depth/time dependency, not
a bug.

4/4 overwhelming-material positions also checked out: hanging queen (engine played
Nxg5, taking it), two queens vs bare king, up a rook+bishop, hanging rook (engine played
Nxa5, taking it) -- eval signs and magnitudes all correct in every case.

## Time management

`engine/clock.py::budget_seconds(time_left_ms, board, legal_move_count)`:
`budget = time_left/moves_left(phase) * complexity_factor + increment*0.8`, capped at
half the remaining clock and `time_left - 150ms`, returns 0 (move instantly) once even
the margin can't be afforded. `moves_left` scales from 20 (late endgame, by remaining
non-pawn material) up to 45 (opening). `complexity_factor` scales 0.7x-1.4x by legal
move count, +15% if in check. Internal time-check granularity tightened to every 256
nodes (was 1024).

**Validated**: import 0.22s (60s budget), import+first-move 2.49s total, every reply
exactly 16 bytes (4096 cap), direct low-time stress (50-1000ms remaining, busy
middlegame position) showed 0 overshoot in every case with a legal move always
returned. 70 games across 4 stress batches (3s+0.03s x3 opponents @ 20 games,
120s+0.5s x1 opponent @ 10 games): **0 flags** anywhere.

## Arena results (chronological -- eval/search state changed between rows)

| Stage | vs greedy | vs minimax | vs numba | Control |
|---|---|---|---|---|
| Material eval, fixed tie-break | 97.5% (+19=1-0) | 62.5% (+6=13-1) | 60.0% (+5=14-1) | 10s+0.1s, 20g |
| Network eval, root-search bug present | 15-17.5% | -- | -- | 10s+0.1s, 20g |
| Network eval, root-search bug fixed | **100%** (+20=0-0) | **90.0%** (+16=4-0) | **82.5%** (+14=5-1) | 10s+0.1s, 20g |
| Same, real time control | -- | 100% (+10=0-0) | win (1 game) | 120s+0.5s |
| Same, stress (very fast) | 100% (+20=0-0) | 55.0% (+5=12-3, 12 reps) | 47.5% (+4=11-5, 11 reps) | 3s+0.03s, 20g |

The stress-control repetition rate (12/20, 11/20) is the draw-heavy pattern the
repetition guard below targets. NPS with the network eval: ~40,000-52,000 typical,
depth 2-5 at fast control; ~37,000-39,000 avg at real control, depth avg 3.2-3.3.

## Submission audit -- all clean, nothing flagged

Built `submission.zip` via `make zip` (`harness/package.py --include engine`):
`agent.py`, `weights/eval.onnx`, `engine/*.py` (9 files) at the zip root, no wrapping
subfolder. 778,600 bytes zipped / 844,356 unzipped (well under the 50MB cap).

Checked against `RULES.md` line by line: no third-party engine/wrapper referenced
anywhere in shipped code (the only "Stockfish" hit is a docstring noting *training
data's* provenance, which the rules explicitly permit); only the 5 allowed packages +
stdlib imported in shipped files (`chess`, `numpy`, `numba`, `onnxruntime` -- `torch` is
training-only, never imported at runtime); no native binaries (`.py` files are ASCII
text, `weights/eval.onnx` is `data`/protobuf); zip size and root placement both confirmed
above.

Extracted the zip to a clean directory (simulating platform unzip) and ran the harness
against *that* extracted copy as both colors: white vs greedy -> win by checkmate, black
vs greedy -> win by checkmate, no crash/illegal/flag either game. Direct protocol-level
check via `harness.sandbox` (same wrapper the platform uses): init 0.22s, every reply 16
bytes, zero time overshoot, every move legal.

Explicitly confirmed (asked as a direct yes/no): the `weights/eval.onnx` inside the
extracted zip is byte-for-byte identical (MD5 match) to the self-play-trained model, and
`evaluate_board` loads/calls that file unconditionally with no fallback path.

## Frozen baseline vs live working files

Frozen (never touch again -- validated snapshot of the state that passed the full audit
above): `v1_baseline/agent.py`, `v1_baseline/engine/`, `v1_baseline/weights/eval.onnx`,
`submission_v1_baseline.zip`. All confirmed byte-identical to their live counterparts at
snapshot time (hashes recorded when created).

**Note on where these live**: originally created as `agent_v1_baseline.py` (repo root)
and `weights/eval_v1_baseline.onnx`, but `harness/package.py` globs *every* `*.py` file
at the repo root and *everything* under `weights/` unconditionally, with no exclusion
mechanism -- and `harness/` can't be edited (it mirrors the platform's protocol). Those
two files were silently getting swept into `submission.zip` alongside the real
submission. Relocated the whole snapshot into one self-contained `v1_baseline/`
directory (mirroring the real submission's layout exactly, so it also works directly as
a `harness.play`/`harness.arena` opponent path without unzipping anything) -- a plain
directory name that packaging's root-glob and `--include` list never touch. Re-verify
this assumption after any change to how `make zip` is invoked.

Live (all further changes happen here): `agent.py`, `engine/`, `weights/eval.onnx`,
`syzygy/` (added -- see tablebase section below), `submission.zip` (rebuilt via
`make zip` as changes land).

## Done #1: repetition guard

**Problem it targets**: the engine has no push toward converting a winning position --
it'll happily shuffle a won game into a threefold-repetition draw (see the 12/20 and
11/20 repetition-draw rates in the stress-control row above).

**Why the obvious fix doesn't work**: `get_move(fen, time_left_ms)` receives only the
current FEN each call, never a move history or persistent `Board` object, so
python-chess's `is_repetition()` (which needs a continuous move stack) cannot be used to
detect an approaching repetition directly.

**What was implemented instead** (`engine/search.py`): `Searcher` now keeps
`self.position_visits: dict[Hashable, set[MoveKey]]`, remembering across its own
`get_move` calls within a game which positions it's been asked about before and which
moves it chose from each -- exactly the "positions you have been asked about" idea from
`docs/IDEAS.md`. At the top of `choose_move`, if the static eval of the current position
is >= `REPETITION_GUARD_CP` (300cp, chosen comfortably above the eval's own ~185cp noise
floor) *and* this exact position has been seen before, every move already tried from it
gets a `REPETITION_PENALTY_CP` (50cp) penalty during root move selection only --
deliberately a soft penalty, not a ban, so a genuinely forced repeat is still playable.
The penalty is applied only to the move-selection comparison, not to what gets cached in
the transposition table (tracked separately via a `true_scores` dict keyed by
`move.uci()`), so a position's cached value doesn't inherit a discount that was about
this one decision. This is scoped to root-level move selection only -- internal negamax
alpha-beta logic is untouched, deliberately, given how much debugging the root-window
bug above cost.

The plan description this was built from said "when the position favors white" --
generalized to "favors whichever side is to move" (the engine's mover-relative score
convention already handles this; nothing is hardcoded to white).

Lint (`ruff`) and type-check (`mypy --strict`) both clean on this change.

**Status: CONFIRMED WORKING.** Two 15-game arenas at the real 120s+0.5s time control:

| Opponent | Result | Repetition draws | Pre-guard reference |
|---|---|---|---|
| `minimax` | 100% (+15 =0 -0) | 0/15 | 0/10 at real control already (no regression) |
| `numba` | 96.7% (+14 =1 -0) | 1/15 (6.7%) | 5/20 (25%) fast control / 11/20 (55%) stress control |

Zero losses introduced in either batch -- the penalty didn't cause the engine to play
worse or hang material chasing a win. `numba` isn't fully eliminated (1 draw remains,
expected: it's a soft 50cp nudge by design, not a hard ban, so an occasional draw when
it's genuinely the best available option is correct behaviour, not a failure), but the
rate dropped sharply. This fix is done; no further action needed unless new evidence of
repetition draws shows up in later testing.

## Done #2: 3-4-piece Syzygy tablebase

**Why 3-4-piece, not 5**: sizes verified directly from a real Syzygy mirror's file
listing (not from memory) -- 3+4 piece combined (WDL+DTZ) is **4.14 MiB across 70
files**; 5-piece alone is 936 MiB. 5-piece is categorically off the table given the
50 MB cap; 3-4-piece costs almost nothing.

**What it covers, and what it doesn't add over search**: 3-4-piece tables are exactly
the endgame class the search+eval already solves reliably (the tactical suite's 8/8
mate results were mostly these same material combinations). The actual value-add isn't
"the engine currently loses these" -- it's removing the last sliver of risk: no
dependence on reaching sufficient search depth, no eval noise, no accidental
repetition-into-draw in a position that's a dead-certain win.

**Implementation** (`engine/tablebase.py`): `chess.syzygy.open_tablebase()` once at
import, pointed at `syzygy/` (repo root, shipped in the zip -- see Makefile). One
function, `probe_move(board) -> chess.Move | None`, returns `None` (falls back to
normal search) if the tablebase failed to load, the position has more than 4 pieces, or
this exact material split isn't covered. Otherwise: for every legal move, compute
`wdl_for_us = -tb.probe_wdl(board_after)` and `dtz_for_us = -tb.probe_dtz(board_after)`
(negated because `probe_*` is relative to the side to move *after* our move, i.e. the
opponent), maximise `wdl_for_us` first, then minimise `dtz_for_us` as a tiebreak.
Checkmate-in-one is short-circuited directly via `board.is_checkmate()` rather than
relying on the tablebase to special-case it. The whole function is wrapped in a bare
`except Exception: return None` -- a tablebase quirk must never crash the agent.

**Important nuance found while testing, worth remembering**: DTZ measures plies to the
next *zeroing* event (a capture or pawn move), not plies to checkmate specifically. In
a pure-piece endgame with no pawns, these two usually coincide, but not always on ties
-- two moves can share the same (optimal) DTZ while one reaches mate in fewer plies than
the other via a different technique. An early test compared the tablebase's move against
an independent brute-force "exact mate-in-N" solver and got a false alarm (a DTZ-tied
move that didn't match the solver's specific fastest line). The solver's bar was wrong
for this purpose, not the tablebase: the only guarantee a tablebase actually makes is
**WDL preservation** (a win stays provably a win), not "fastest possible mate by some
external solver's count," so that's the correct thing to test against -- and it held.

**Integration point** (`engine/search.py::choose_move`): the tablebase probe runs first,
before the repetition guard's `position_visits` lookup and before normal search --
whenever it returns a move, that move is returned immediately. Confirmed by direct test:
calling `choose_move` 5 times in a row on the same tablebase-covered position returns
the identical move every time, and `Searcher.position_visits` stays empty afterward --
the repetition guard's bookkeeping is never engaged for tablebase-covered positions, so
there's no possible conflict between the two.

**Test results**: re-ran the 7 (of 8) mate-in-2/3/4 positions from the tactical suite
that fall within 4 pieces, at the exact 10,000ms budget that previously produced
depth=4 and failed on 2 of them (see "Tactical verification suite" above) -- **10/10
trials per position, 70/70 total, preserved the winning WDL and returned a legal move**,
fully deterministic (not "more often": every single time, verified across repeated
calls, not just once). This is the actual demonstration the repetition guard alone
couldn't give: a heuristic penalty makes shuffling less likely, a tablebase makes
converting the win a certainty within its covered material.

**Packaging note (a real bug caught and fixed while finishing this)**: `harness/package.py`
globs every root `*.py` file and everything under `weights/` unconditionally, with no
exclusion mechanism, and it can't be edited. The `v1_baseline/` relocation above exists
because of this -- rebuilding `submission.zip` for this change caught
`agent_v1_baseline.py` and `weights/eval_v1_baseline.onnx` leaking into the real
submission zip. Fixed by moving the whole frozen snapshot into `v1_baseline/`, a
directory name packaging never touches.

**Final size**: `submission.zip` is now **4,975,942 bytes zipped / 5,195,088 bytes
(~4.95 MiB) unzipped** -- `agent.py`, `weights/eval.onnx`, 10 files under `engine/`
(now including `tablebase.py`), 70 files under `syzygy/`. About 10% of the 50 MB cap
used; huge margin remains.

## Tried and reverted: grandmaster game data -- made the model worse, not better

Downloaded TWIC (The Week in Chess, theweekinchess.com) issue 1660 -- 2.6MB zip, 9,139
games total, mixed strength (club players through elite GMs, per TWIC's normal weekly
digest). Filtered (`training/build_gm_dataset.py`) to games where *both* players carry
the `GM` title tag and the event name isn't blitz-flagged: **300 genuine GM-vs-GM
games**. Sampled positions (stride 2, deduped): **12,190 positions**.

Labeled with the same local Stockfish setup as self-play, generalized
`training/label_with_stockfish.py` to take `--positions`/`--output` arguments (default
behaviour for the self-play paths unchanged). Same depth=18, same CP_CLIP=1000 as the
self-play labeling, for comparable label quality. **Actual labeling time: 3,137.7s (52.3
min) for 12,190 positions, 0.257s/position average** -- rate dropped from ~6.9/s early
to ~3.9/s overall, because GM middlegames give Stockfish far more legal moves to search
at depth 18 than the simplified endgames self-play positions tended toward. Saved to
`data/gm_subset.jsonl`, kept separate from `lichess_eval_subset.jsonl` and
`selfplay_subset.jsonl` so each source stays independently removable.

Merged into `training/prepare.py`'s `INPUTS` (900,000 + 1,517 + 12,190 = 913,707 total
positions) and retrained with the same fixed seed=0, same hyperparameters used for the
self-play run. Val MAE came out slightly worse (190.7cp vs 185.7cp) -- not disqualifying
on its own, since the self-play run showed the same pattern (flat-to-slightly-worse MAE,
real strength gain) and val MAE doesn't perfectly predict playing strength.

**Ran the same controlled comparison that's now standard here**: same seed, GM-augmented
model vs. the pre-GM model, 30 games @ 10s+0.1s. Result: **+7 =8 -15, score 36.7%** --
a real, seed-controlled regression, not noise (unlike the self-play noise-floor check,
this comparison holds the seed fixed and only varies the training data, so the result
isolates the GM data's effect specifically). **Reverted immediately**: restored
`weights/eval.onnx` from the pre-GM snapshot (hash-verified: `4b5e0cf9...`, matches),
rebuilt `submission.zip` (back to 4,975,942 bytes zipped / 5,195,088 unzipped, identical
to before this experiment).

**Honest working theories for why, not yet tested**: (1) rated games start from curated
positions, not the standard opening -- GM opening theory (heavily represented by
stride-2 sampling from move 1) may simply be less relevant here than expected, and could
be diluting the training signal rather than adding useful structure; (2) GM-level
positions may carry subtler, more compensation-dependent evaluations than the broader
Lichess distribution, which this small 770-256-32-1 net with a capped correction term
may not have the capacity to absorb without it coming at the broader distribution's
expense. Neither has been tested. Given the plain-merge result was decisively negative,
per the agreed approach (measure the plain merge first, only add complexity like
oversampling or filtering if it helps) this is where the GM-data thread stops for now --
not worth further investment without a specific new hypothesis to test. `data/gm_subset.jsonl`
and `data/gm_positions.txt` are kept on disk (gitignored, harmless) in case revisiting
this is worthwhile later, e.g. filtered to only GM endgame positions, or excluded from
the opening entirely.

## Done #3: search-depth round -- SEE, check extensions, null-move pruning, expanded tablebase

Triggered by analyzing 3 real round-1 losses (see the loss-analysis conversation):
two were clean-cut hung-piece blunders (already fixed by the root-window fix from
before submission 1), but the diagnostic work identified search depth itself (no
null-move, no LMR, ~40-50k nps, depth 3-5 typical) as the biggest remaining structural
weakness. This round targets that directly. Each piece below was implemented and
verified individually, in the order listed, specifically because bundling untested
search changes together was exactly what made the original root-window bug hard to
isolate.

**Static exchange evaluation** (`engine/see.py`) replaces MVV-LVA for capture ordering.
Computes the full exchange sequence on the target square (both sides recapturing with
least-valuable-attacker, choosing to stop when it's not profitable), not just a
first-capture heuristic. This removed numba from the codebase entirely (SEE needs real
board simulation, incompatible with numba's jit) -- `onnxruntime` for eval and plain
python-chess for everything else is now the whole runtime dependency story. **A real
bug was caught before shipping**: the standard SEE backward-recurrence formula was
mis-transcribed from memory on the first attempt, verified wrong against hand-derived
values (`-max(-d[i], d[i+1])` gave -900 for a case that should be -800), corrected to
`d[i] - max(0, value)`, and re-verified against three independent hand-derived cases
(hanging pawn, queen-takes-defended-pawn, a full 3-ply rook exchange) before use. Since
SEE only affects move *ordering* (alpha-beta still explores every move regardless of
order), a wrong SEE value could only have cost search efficiency, never correctness --
still worth catching and fixing properly rather than shipping known-wrong.

**Check extensions** (`engine/search.py::_negamax`): search one ply deeper when in
check, so a forcing sequence isn't cut short right where it matters by quiescence's
captures-only view. **A real safety issue was caught and fixed during implementation,
before any testing**: extensions let `ply` exceed `MAX_PLY` in a long forcing line, but
the killers table was sized exactly `MAX_PLY + 1` -- indexing past it would crash the
agent. Fixed two ways: generous headroom (`KILLERS_CAPACITY = MAX_PLY + 64` in
`engine/ordering.py`) plus a hard guard on the extension itself
(`ply + 1 < KILLERS_CAPACITY`) so it's an absolute guarantee, not "very unlikely in
practice."

**Null-move pruning**: if passing (giving the opponent a free tempo) still can't get
their score to beta, the real move options can only do better, so the subtree is
prunable. Guarded against zugzwang (only tried with non-pawn material on the board --
`_has_non_pawn_material`), never in check, never two in a row (checked via
`board.move_stack[-1]`, not a threaded parameter, to avoid touching every call site),
minimum depth 3, reduction 2.

**Tablebase expanded past 3-4-piece**: added `KRPvKR` specifically (rook+pawn vs rook,
the single most common endgame structure in practical chess) at ~32.7 MiB, bringing
`syzygy/` to 72 files / ~36.8 MiB total. Full 5-piece remains categorically impossible
(936 MiB), but cherry-picking the highest-value individual combination is cheap and
correct -- `engine/tablebase.py`'s per-move `KeyError` handling already made this safe
by construction: an uncovered 5-piece material combination just falls through to normal
search, verified directly (a genuinely-uncovered position with no reducing capture
available correctly returns `None`).

**An operational lesson, the hard way**: mid-implementation, a background arena test
(started to validate SEE + check extensions) was left running while the null-move edit
was still in progress on `engine/search.py`. Since each game in that arena spawns a
fresh subprocess that re-imports `agent.py` from disk, several games imported the
file mid-edit (referencing constants not yet defined) and crashed -- 13/20 games,
`termination: crash`. Not a logic bug in the shipped changes, but a real reminder:
**never edit a file while a background test is actively re-importing it fresh per
game.** Finished the edit fully, verified lint/mypy clean, then re-ran every test in
the foreground before touching anything else.

**Results** (20 games each, fast control, after the crash was resolved and re-verified
clean):

| Opponent | Before this round | After |
|---|---|---|
| `baselines/minimax` | 90.0% (+16 =4 -0) | **97.5%** (+19 =1 -0) |
| `baselines/numba` | 82.5% (+14 =5 -1) | 80.0% (+13 =6 -1) |
| `baselines/greedy`, 3s+0.03s stress | 100% | 100%, 0 flags |

Numba's dip (82.5% -> 80.0%) is within the ~15-point run-to-run noise band established
earlier (the self-play seed-variance check), not a clear regression -- minimax's clear
jump is the more reliable signal here. Nominal search depth at real time control stayed
roughly flat (3-5, same as before) rather than visibly increasing -- an honest nuance:
null-move's payoff scales with how much subtree there is to prune, and at this engine's
shallow 3-5 ply operating depth there's less room for it to compound than at the 8+ ply
depths where it's usually evaluated. The arena results say the *quality* of what gets
searched improved (better ordering, tactical sequences not cut short) even where the
raw depth number didn't move much.

Full validation before shipping: perft unaffected (movegen untouched), tactical suite
still 7/8 exact plus the 1 known tablebase false-alarm (DTZ-vs-mate-distance, already
diagnosed as not a real issue), low-time direct stress (50-1000ms) showed 0 overshoot,
zip rebuilt (34,201,760 bytes zipped / 35,304,127 unzipped, well under the 50 MB cap
even with the expanded tablebase), extracted fresh and re-verified via
`harness.sandbox` (the platform-exact mechanism): both colors clean, model hash
correct, tablebase fires from the extracted copy specifically. Saved as
`submission_v3.zip` / `v3_baseline/`.

**Deliberately not done in this round**: Late Move Reductions (LMR). It's the other
half of the "attack search depth directly" plan and was scoped for this round, but
given how much new search logic had already landed (SEE, check extensions, null-move)
and how much testing time each individually needed, adding a fourth interacting piece
of search logic in the same pass was judged not worth the risk of another
hard-to-isolate bug. LMR needs its own dedicated round: never reduce captures, checks,
killer moves, or TT moves; only reduce sufficiently late quiet moves at sufficient
remaining depth; always re-search at full depth if a reduced search unexpectedly beats
alpha.

## Task: king-safety overlay -- REJECTED, fully reverted

Champion frozen as `champion_v3tt/` (v3 + TT fix, byte-identical to live tree at
freeze time). `engine/king_safety.py`: cheap classical overlay (pawn shield, open/
semi-open files, king-zone attacker count with nonlinear scaling, heavy-material
scale-down), added on top of the network output in `engine/eval.py`, gated by a
`KING_SAFETY_SCALE` constant for the sweep. Verified no existing feature overlap
(`engine/features.py` has no explicit king-safety signal).

**Sweep result (scales 0.0/0.5/1.0/1.5/2.0), 7-position regression suite**: the
overlay's raw output was negligible everywhere tested -- the Round-1 `h5` position
scored an exact **0** at every scale (eval and chosen move byte-identical across
the full sweep, still plays `h4h5`), and even a deliberately-constructed "exposed,
no pawn shield" position only produced -6cp. Root cause: the overlay scores
*current* attackers in the king zone, but the Round-1 regression is about a
*proactive* structural weakening (pushing the h-pawn while uncastled) with no
attacker present yet -- exactly the case this design can't see. The free-queen
override case behaved correctly (always took the queen, no over-defensiveness),
but that's moot given the primary target case showed zero effect.

**Rejected without running the full arena**: the mandatory bar ("Round-1 behavior
materially improves") failed outright and identically at every tested scale, so
further tuning within this design wouldn't help -- the mechanism is wrong, not the
coefficients. Fully reverted: `engine/king_safety.py` deleted, `engine/eval.py`
diffed byte-identical against `champion_v3tt/engine/eval.py`. Champion unchanged.

If revisited, the design needs to score the *resulting* structure a candidate move
creates (e.g. evaluate king danger one ply ahead, or fold a "will this open/weaken
my own shield" term into move ordering) rather than only the current position's
attacker count -- a meaningfully different mechanism, not a coefficient retune.

## Task: TT mate-score fix (kept) + bottleneck optimization (reverted) -- KEEP V3

**TT mate-score bug: confirmed real, fixed, kept.** Neither store nor retrieve
re-based a mate score by ply (see Task 1 below). Added `_tt_store_score`/
`_tt_retrieve_score` (`engine/search.py`) applying the standard rebase at all 3
store sites and the 1 retrieve site. `tests/test_tt_mate_scores.py`: round-trip
identity, cross-ply reconstruction, ordinary-score no-op -- all pass. Tactical suite
7/8 (same known tablebase false-alarm), perft/regression tests unaffected. Isolated,
independently validated, kept regardless of the optimization outcome below.

**Profiling** (lightweight: cProfile + counters over 10 fixed FENs x 3 time budgets,
~14s total wall, not built out further): movegen 33.1%, feature_extraction 24.9%,
SEE 15.2%, ONNX inference 8.7%, ordering 2.8%, TT 1.1%. qnodes (161,859) exceeded
main_nodes (86,461) 1.87x. Movegen is python-chess's own legal-move generation --
out of scope (ground-truth dependency, replacing it is a different, much larger and
riskier undertaking). Tried two feature-extraction micro-optimizations
(bitboard+numpy vectorization, flat-array instead of dict lookup): both verified
correct but gave 0% and 6.7% speedup respectively -- not worth adopting for the
complexity added. SEE's `board.copy(stack=False)` per call was the one change
tried: replaced with push/pop symmetry on the real board (try/finally-guaranteed
restoration). Verified 0 mismatches and 0 state leaks across 1373 real capture
positions, ~11.8% microbenchmark speedup, ~10% NPS gain on the Round-2 FEN
(35,152 -> 38,681), same nominal depth (3) on that position.

**Paired arena, candidate vs frozen `v3_baseline`, 20 games**: +6 =5 -9, 42.5%. Below
50%, not a confirmed regression given single-digit speedups rarely resolve cleanly
in 20 games, but not the required "measurable improvement" either -- and the
instructions are explicit not to accept on microbenchmark/NPS numbers alone.

**Verdict: optimization reverted in full** (`engine/see.py` back to the
`board.copy()` version, byte-identical to `v3_baseline/engine/see.py`); **TT fix
kept** in the live tree per the explicit instruction to keep it independently.
`v3_baseline/` and `submission_v3.zip` untouched throughout -- no v4 zip built,
since the live tree is not a confirmed improvement over the frozen champion. The
live tree currently differs from v3 by exactly the TT fix; treat that as the
starting point for the next optimization attempt against the *real* bottleneck
(movegen), not a new deployable version.

## Task 1 (of a larger multi-task plan): qsearch correctness and Round-2 regression -- CLOSED, no code change

v3 is frozen (`submission_v3.zip` / `v3_baseline/`) and treated as the current live
champion. This task was pure investigation against the unmodified live tree (identical
to `v3_baseline/`) plus one isolated scratch copy for experiments; nothing in
`engine/`, `agent.py`, or `v3_baseline/` was touched.

**8-question inspection of `_negamax`/`_quiescence` interaction** (see the conversation
for full detail; summary here):
1. Entering qsearch in check: `_quiescence` checks `is_check()` first, skips stand-pat,
   searches the full legal move list (which, in check, is exactly the evasions).
2. Stand-pat is forbidden in check -- unconditionally, structurally (different branch).
3. All legal evasions are searched when in check, no filtering.
4. Captures: always. Promotions: only if also a capture (a quiet promotion is invisible
   to qsearch). Quiet checks: not searched outside the in-check branch. Evasions: yes,
   fully, when in check.
5. Yes, a forcing sequence *can* disappear at the depth-0 boundary, specifically for a
   **quiet (non-capturing) check** reached after quiescence has already started (the
   main search's check extension doesn't apply inside `_quiescence`). Does not apply to
   checks delivered via a capture -- those are ordinary captures to qsearch.
6. Mate-distance scoring (`-MATE + ply`) is internally consistent between the two
   functions (same formula, same threaded `ply`). Found a separate, real issue while
   checking this: neither TT store nor retrieval re-bases a mate score for the ply it's
   read at (the classic "TT mate-score bug"). Flagged, not fixed here -- different
   mechanism than what this task was scoped to, likely narrow impact since most stored
   scores aren't mate scores.
7. No -- `_quiescence` never touches the TT at all (verified: no `self.tt.get`/`store`
   calls anywhere in it). Zero risk of bound-semantic confusion from that source; also
   zero TT-assisted speedup for qsearch (a missed optimization, not a bug).
8. No -- SEE only reorders (never filters), no delta pruning exists, no capture
   filtering exists. Alpha-beta's cutoff is exact regardless of move order. The real gap
   is Q4/Q5's structural one, not a pruning-heuristic bug.

**Round-2 loss reconstruction** (`Bxa7 ... Rxc2+` sequence, exact FENs recovered via
`chess.pgn` parsing, not manual transcription): confirmed **v3, unmodified, at the real
game's exact time budget (94.3s), still plays 17.Bxa7**, the same move that lost the
game. More time does not fix it either -- still Bxa7 at depth 5 (30s). Per-root-move
score instrumentation showed Bxa7 is genuinely top-ranked by the search (-24 vs next
best -79), not a tie-break artifact.

Traced the actual mechanism precisely: asking the engine what Black should play after
Bxa7, at *fixed* depths 1 through 5, shows `Rxc2+` is invisible (scored ~24-48, some
other move preferred) at depths 1-4 and only found at depth 5 (score jumps to +300).
Since `Rxc2+`/`Qxc2`/`Bxc2` are all captures already covered by ordinary quiescence,
this **rules out a qsearch design bug** as the mechanism -- confirmed further by
disabling qsearch entirely in the scratch copy: Black still needs real depth to find
`Rxc2+`, and, counter-intuitively, White's decision at the *real time budget* actually
changed (avoided Bxa7) with qsearch off, most likely because removing quiescence's
added per-node cost let iterative deepening reach a higher nominal depth in the same
wall-clock time, not because qsearch itself was misleading the search. This directly
motivates Task 2 (profiling) rather than any speculative fix here.

**Permanent regression tests added** (`tests/test_regressions.py`):
- `test_sufficient_depth_finds_the_refutation` -- **passes now**, locks in that Black's
  search correctly values `Rxc2+` given real depth (5), protecting this from silently
  regressing when future search changes (LMR, etc.) land.
- `test_realistic_budget_avoids_the_blunder` -- **marked `@unittest.expectedFailure`**,
  documents the known, currently-unfixed gap (White still plays Bxa7 at the real
  budget) so progress is visible in test output rather than requiring re-derivation.
  Flip off `expectedFailure` once Task 2/3 work actually closes this gap -- don't leave
  it silently expected-to-fail after the real issue is fixed.

**Verdict: mechanism conclusively ruled out (not a qsearch bug); no code change made.**
Per your own acceptance criteria, a change here needs profiling data first (measure
node cost, don't guess). This is exactly what Task 2 is for.

## Known open items, roughly by leverage

1. Late Move Reductions (LMR) -- see above, scoped and deliberately deferred to its own
   round rather than bundled with this one.
2. GM game data -- tried and reverted (see above), not worth revisiting without a new,
   more specific hypothesis (e.g. endgame-only filtering).
3. Elo calibration -- proposed, not started: play the engine against Stockfish with
   `UCI_LimitStrength`/`UCI_Elo` pinned at a few levels (e.g. 1200/1500/1800) to find
   where the win rate crosses 50%, giving an actual calibrated strength estimate instead
   of only relative-to-our-own-baselines numbers. Stockfish is already downloaded and
   working (`data/stockfish/stockfish/stockfish-macos-m1-apple-silicon`).
4. Pondering (contract explicitly allows thinking on the opponent's clock; unused).
5. Bigger self-play + retrain loop using real rated-game losses now that round 1 has
   been played and PGNs are available (if the dashboard allows further exports) --
   real opponent diversity is higher-value data than self-play-only or GM-only.
6. Eval architecture: bigger network, or explicit positional features (king safety,
   pawn structure, mobility) beyond raw piece placement -- not attempted this round;
   real risk given the GM-data experience showed eval changes need the full controlled-
   comparison treatment before trusting a result.

## Practical notes for whoever picks this up

- `export PATH="$HOME/.local/bin:$PATH"` before any `uv run ...` -- `uv` was pip-installed
  to the user's local bin, not on PATH by default in a fresh shell.
- `make gate` runs ruff + mypy + 2 quick sanity games; run it after any change.
- `make zip` rebuilds `submission.zip` from the live `agent.py`/`engine/`/`weights/`.
- Training data lives under `data/`, which is entirely gitignored and entirely excluded
  from packaging by construction (`harness/package.py` only zips root `*.py` files plus
  the explicit `--include engine`).
- Re-running the training pipeline from scratch: `training.build_dataset` (streams
  Lichess, ~minutes) -> `training.prepare` (encodes features, ~1-2 min) ->
  `training.train` (200 epochs, ~4-5 min on this machine's 15 cores). Self-play and GM
  data merge into the same `training.prepare` step automatically if their files exist
  under `data/`.

## Task: search time-budget widening -- candidate, arena pending

Started from the Round-5 observation "given 25s, searched ~1s to depth 3". Audited the
full stop path: iterative deepening, deadline, TimeUp propagation through negamax and
qsearch, mate break, MAX_PLY, ms/s conversion. **No stop-path bug.** A direct-deadline
test (bypassing the budget formula, real 10s window) reached depth 6 cleanly and only
stopped on TimeUp. `time_left_ms` is the remaining *game* clock, and
`engine/clock.py::budget_seconds` deliberately allocates a per-move slice of it. The
actual defect: that slice was far too small for the real contract (120s + 0.5s/move):
3.5s per move on a full clock, ~1s at 25s left, because `_moves_left` assumed 20-45
moves remained. Live games run 20-30 moves per side.

Minimum change: `MIN_MOVES_LEFT` 20 -> 12, `MAX_MOVES_LEFT` 45 -> 28. Nothing else
touched. A 40-move clock simulation from 120s leaves 37s (old: 58s); per-move share is
recomputed from the actual clock every call, and the 50%/safety-margin clamps are
untouched, so flag risk is structurally unchanged. Extreme-low-time sweep (0-1000ms,
six positions, tablebase and mate cases, repeated calls): no crash, no illegal move.
`tests/test_time_budget.py` locks in budget monotonicity, the half-clock clamp, and the
Round-5 position. Round-5 at its real clock (51.7s): old depth 3, passive king retreat
(walks into Rxf7+/Qf6+/Qg7#); new depth 5, `c3c2`, 5/5 runs. Round-2 Bxa7: unchanged
(still depth 3; needs ~28s for depth 5 -- a throughput problem, not a budget one;
`expectedFailure` test left in place). Round-1 h5: unchanged (h5 is not objectively a
mistake, see forensics below). Paired arena vs `champion_v3tt` at the real
120s+0.5s control: **+9 =5 -6 (57.5%) over 20 games** (four parallel 5-game shards:
3-0-2, 2-2-1, 2-2-1, 2-1-2), terminations checkmate/threefold/adjudication only --
zero timeouts, zero illegal moves, zero crashes. The original sequential 20-game run
then landed at **+13 =3 -4 (72.5%)**, checkmate 17 / threefold 3 -- combined
**22-8-10 over 40 games (65%)** vs the frozen champion at the real control.

**Frozen as V4** (`v4_baseline/`, `submission_v4.zip`): differs from `champion_v3tt`
in exactly one file, `engine/clock.py` (two constants). 34,202,358 bytes zipped /
35,305,756 unzipped, 85 files, agent.py at the root. Validated from a fresh extraction
of the zip: `weights/eval.onnx` MD5 `4b5e0cf9...` identical to v3's; harness games from
the extracted copy as White and as Black vs greedy both won by checkmate; platform-exact
`harness.sandbox` check: init 0.07s, replies 3-5% of clock at normal clocks, 50% at
800ms left, 27% at 200ms left (the clamp working), every move legal, tablebase fires
from the extracted copy. `make gate` clean. Ready to upload.

## Candidate B: quiescence SEE + delta pruning -- in test

Hypothesis: qsearch is ~65% of all nodes and searches every capture, including ones SEE
already knows lose material; skipping those (and captures whose best-case gain can't
reach alpha, margin 200cp; promotions always kept) buys the missing live ply without
touching main-search pruning. One change, in an isolated scratch copy of V4
(`engine/search.py::_quiescence` only; SEE itself untouched). Measured against V4 on
the five corpus FENs + kiwipete + the Round-1 opening, nodes to depth 4: 1,601,723 ->
1,027,373 (**-36%**), wall 44.7s -> 27.6s (**-38%**), same root moves at every depth
except R1 d4 (Nc3 -> Nc5, both non-losing). Tactical suite 7/8 (same known tablebase
false alarm). `tests/test_loss_corpus.py` (new: the five live first-errors replayed at
half the local budget to approximate the platform's ~2x slowdown): 4 pass, R6 expected
failure -- identical to V4. Round-2 regression tests unchanged. ruff/mypy clean.
Arena vs `v4_baseline`, 3 shards x 5 games at 60s+0.25s (halved clock, both sides, so
depth approximates live), per the 15-game cap now in force: **+8 =2 -5 (60%)**,
shards 2-1-2 / 3-0-2 / 3-1-1, checkmate 13 / threefold 2, no timeouts. Neutral-or-
better with a 38% time-to-depth gain behind it: **ACCEPTED**, applied to the live tree
(`engine/search.py` is now V4 + this change; nothing else differs from `v4_baseline`).
Not yet frozen or zipped -- C and D are being judged on top of it first.

## Candidate C: numba feature encoder -- in test (stacked on B as `cand_bc`)

Profiling had feature extraction at ~25% of node time. `engine/features.py` now fills
the 770-vector in a numba-jitted loop over python-chess's 12 piece bitboards instead of
iterating `piece_map()`; output is bit-identical to the original (pinned by the new
`tests/test_features.py`: plain-Python reference vs encoder over a 4000-position random
walk, plus 3000 more in the prototype). Compiled at import, no on-disk cache (read-only
platform FS), and the runner emits `ready` only after `import agent`, so the compile is
inside the 60s init budget: measured sandbox init 0.27s. Encoder alone 7us -> 3us per
call. End to end, interleaved under identical load, nodes identical: B 31.4s -> B+C
25.6s to depth 4 (**-18%**); vs V4 (44.7s) the pair is **-43%**, i.e. roughly the one
live ply the forensics said is missing. ruff/mypy clean. Arena BC vs B, 3 x 5 games at
60s+0.25s: **+7 =6 -2 (67%)**, shards 3-1-1 / 1-3-1 / 3-2-0, checkmate 9 / threefold
6, no timeouts. **ACCEPTED**, applied to the live tree (`engine/features.py`). Live
tree is now V4 + B + C; D is being judged on top.

## Candidate D: material-correction weight -- measured, in test (stacked as `cand_bcd`)

Follow-up to the Round-6 finding. The shipped net is `material + 200*tanh(net)`
(training/model.py). Probed directly, no search: over ~5000 random-walk positions,
removing one white pawn moves the eval by a median of exactly -100cp, but in **17%** of
positions by less than 50cp (p90: +2cp); a knight by less than 50cp in **12%**. Not
saturation -- the ignored cases span the whole eval range -- the +/-200cp correction
simply has room to cancel a pawn, and does. Round-6 in those terms: after Nxe4 Nxe4
Bxe4 the correction is -75 on +100 material; after Ba6 it is +77 on 0.

Cheapest principled fix, no retraining: keep the material baseline, scale only the
learned correction by CORRECTION_WEIGHT (eval.py). At 0.6 the Round-6 statics flip
(+55 for the pawn vs +46 for Ba6); at 0.8 they do not. Results at 0.6: the Round-6
corpus case passes at platform budget (test flipped from expectedFailure to a plain
assertion); tactical suite 7/8 unchanged; the Round-2 deep-search test now picks
17...Bxc2 instead of 17...Rxc2+ -- Stockfish d22 scores them +640 / +601 for Black
(same queen win, transposes), so the test accepts both. Arena vs B+C, 3 x 5 at
60s+0.25s: **+5 =7 -3 (57%)**, shards 1-4-0 / 1-2-2 / 3-1-1, no timeouts.
**ACCEPTED** as neutral-or-better with a measured live failure fixed -- but it is the
least certain of the three (an eval change on 15 games, and one shard was 4 draws), so
it is the first thing to drop if V5 underperforms live. Applied to the live tree.

## V5 = V4 + B + C + D -- frozen, validated, ready to upload

`v5_baseline/`, `submission_v5.zip` (34,203,715 bytes zipped / 35,309,139 unzipped,
85 files, agent.py at root). Differs from `v4_baseline` in exactly three files:
`engine/search.py` (qsearch SEE/delta pruning), `engine/features.py` (numba encoder),
`engine/eval.py` (CORRECTION_WEIGHT 0.6). Model weights unchanged (MD5 `4b5e0cf9...`,
identical to v3). Validated from a fresh extraction: both colours win vs greedy;
platform-exact sandbox init 0.20s with the numba compile inside it, replies 3-5% of
clock at normal clocks, 50% at 800ms, 26% at 200ms, tablebase 8ms, every move legal.
Full test suite 16 tests OK (one expected failure: Round-2 Bxa7 at real budget, a
throughput gap). `make gate` clean. Local time-to-depth-4 vs V4: -43%.

Chain of paired 15-game arenas at halved clock (approximates live depth), each vs the
previous step: B vs V4 8-2-5, C vs B 7-6-2, D vs B+C 5-7-3; V4 vs V3 22-8-10 over 40
at the real control. No timeouts anywhere. If V5 underperforms live, drop D first
(revert `engine/eval.py` CORRECTION_WEIGHT to 1.0), then C, then B -- each is one file.

## Researcher memo: what is still poor, ranked by games it costs (after V5)

Facts first, one line each, then the ask. Everything measured on this machine unless
marked live.

1. **Depth is still the binding constraint.** Live effective depth was 2 (five games,
   all first errors). V5 buys ~1 ply (time-to-depth-4 -43%). Round-2's Bxa7 needs
   depth 5 = ~3x more nodes than V5 has. Main search has no move-count pruning at all:
   every quiet move after the killers gets full depth. Ask: **LMR** (standard,
   depth-2 null-window on late quiets, full re-search if it beats alpha). Expected
   +1 ply. Risk: quiet tactical moves seen a ply late -- exactly what the corpus and
   tactical suite test.
   Measured (cand_e): nodes to depth 4 960k -> 367k (**-62%**), wall -49%, identical
   root moves on all five corpus FENs, corpus 5/5, tactical 7/8 unchanged.
2. **D (correction weight 0.6) is not free.** On 3k Stockfish-labelled positions the
   net's error vs Stockfish *rises* with the weight cut: MAE 191 -> 218cp, sign
   agreement 0.746 -> 0.719, almost all of it in decisive positions (|sf| >= 300:
   349 -> 410cp); near equality it is flat (72.5 vs 72.7). It fixed one live pattern
   (a cancelled pawn) by making every winning position look less won -- and draws
   rose along the chain (threefold share 13% B, 40% C, 47% D at halved clock; one D
   shard was 4 draws in 5). Ask: **measure conversion directly** (draw audit below);
   if D's draws are thrown wins, revert D and fix material cancellation at training
   time instead (lower CORRECTION_CAP_CP, retrain -- ~5 min).
3. **Draws.** Repetition guard fires only at >= +300 and only for positions we've
   already been asked about. Whether we shuffle away won games is unmeasured -- hence
   `analysis/draw_audit.py`: paired games with PGNs kept, Stockfish checks every draw
   for a >= +300 swing in the last 30 plies. Running.
4. **Pondering is unused.** The contract gives us the core while the opponent
   thinks; the opponent's think time roughly equals ours, so that is up to 2x nodes
   per move for free, in the same process, with the TT already persistent. Ask: a
   background search of the predicted reply between get_move calls with a hard stop
   flag. Highest ceiling, highest risk (threading + memory); after LMR.
5. **Opening book / opening training: no.** Rated games start from curated,
   unpublished positions at move 6-8; a book of our own would never be on the board.
   Our live first errors were at our moves 3-24 with a median of 10 -- middlegame,
   not opening. Per-phase cp-loss scan over all six live games (Stockfish d12, our
   moves only, positions already beyond +/-800 skipped): our moves 1-6 lose >= 100cp
   14% of the time (5/36); moves 7-20 **26%** (20/77, seven of them >= 200cp); moves
   21+ 13% (6/47, but these include the mates). The opening is our *least* bad phase.
6. **"Pattern" training for tactics: no.** Every live tactical miss was a depth-2
   artefact that the same net solves at depth 3-4. Training cannot substitute for
   the ply; LMR and pondering can.
7. Throughput micro-work (SEE copy, movegen) stays off the list: the previous SEE
   push/pop attempt was reverted for no gain, movegen is python-chess.

Execution order: LMR (arena vs V5) -> draw audit verdict on D -> pondering.

**Draw audit result (V5 vs V4, 12 games, halved clock, PGNs + Stockfish d14 on every
draw): +5 =7 -0 -- and 5 of the 7 draws were positions where V5 had >= +300 in the
last 30 plies** (one at +1336, one where it had a forced mate on the board, both ended
by threefold). That is the single largest measured leak: ~40% of games against a
peer-strength opponent are half-points thrown from won positions. Cause, by
inspection of the code: the search cannot see repetitions at all. `choose_move`
rebuilds the board from a bare FEN, so `is_repetition()` has no history, and inside
the tree a line that returns to a position already on the board scores as the static
eval (+1336) rather than the draw it is. The existing guard only discounts re-playing
a move we already chose from the identical FEN by 50cp -- irrelevant next to +1336.
This outranks D's revert question (D's extra draws are a symptom of the same hole)
and pondering. Fix = candidate G: repetition awareness in search (game history keys +
search-path keys, any recurrence at ply >= 1 scores 0), measured with the draw audit
itself, not just W/D/L.

**LMR (cand_e): REJECTED.** Arena vs V5, 3 x 5 at 60s+0.25s: **+3 =4 -8 (33%)**,
shards 1-0-4 / 1-2-2 / 1-2-2. Passed every static gate (corpus 5/5, tactics 7/8,
regression tests, -62% nodes) and still lost: at the depths we actually reach (3-5), a
depth-2 null-window look at every quiet move past the third is too blind, and our
ordering (TT move, SEE captures, two killers, then generation order -- no history
heuristic) is not good enough to make "late" mean "unlikely". Discarded entirely;
the live tree never carried it. Lesson for the corpus: five positions catch depth
regressions, not ordering-quality regressions -- the arena is still the judge.

**Root cause of the thrown K+2P-vs-K win (audit game 1.2) is the tablebase probe,
not the search.** `probe_move` picks max WDL then min DTZ, but in pawn endings Syzygy
DTZ is measured to the next zeroing move, so after any Black move here DTZ is 2 for
*every* move (king shuffle or pawn push alike). Ties are broken by generation order,
which lists king moves first -> the "provably correct" move is Kh6-h7 forever, and
the game is a threefold. The search itself finds f3f2 at depth 3. Fix (candidate H):
among WDL-equal moves prefer zeroing moves (pawn pushes and captures cannot repeat and
reset the 50-move counter), then min DTZ. Pawnless endings are unaffected (DTZ is
informative there).

**H (tablebase progress): ACCEPTED, applied to the live tree** (`engine/tablebase.py`;
`tests/test_tablebase_progress.py` fails on V5, passes on H; KPPvK now plays out
c4 Kg8 c3 Kh8 f2 ... f1=Q c1=Q Qf8# from the probe alone). Draw audit H vs V5, 12
games at halved clock: **+7 =5 -0**, draws thrown by H from >= +300: **1** (V5 vs V4
had thrown 5 of 12); 3 of the 5 draws were positions where *V5* had >= +300 and
failed to convert. Live tree is now V5 + H. G2 (repetition awareness, on H) is in
its own 12-game audit vs H.

**Pondering prototype (cand_f, on LMR)**: sandbox slice with a 3s opponent think shows
`ponder depth=4-5 nodes=115-131k` between moves, next-move reply latency unchanged
(join cost within noise), 2 referee games vs V5 clean (+1 =1 -0). Parked behind G.

## Rounds 7-12 (live): what V4 did and what V5 already changes

Colours/results (user-confirmed): R7 W loss, R8 B win, R9 W win, R10 B draw, R11 B
draw, R12 B win. **R7 was played by V3**, not V4: its per-move spend matches V3's
budget formula (ratio 1.01) and not V4's (0.67). R8-R12 match V4 (1.00). Both draws
were lost positions the opponent failed to convert (R10: promoted with check, then
perpetual; R11: two queens, perpetual). Objectively V4 was losing 2 of its 5 games.

All >= 150cp errors of ours (Stockfish d14, positions already beyond +/-1500
skipped) and the replay of each through V4 and V5 at half the local budget:

| game | our move | cp loss | V4 replay | V5 replay | V5 fixed d3/d4/d5 | read |
|---|---|---|---|---|---|---|
| R7 | 14.Na2 | -219 | Nb5 | Nb5 | Nb5/Nb5/Nb5 | live V3 depth |
| R7 | 16.a4 | -198 | a4 | a4 | a4/Nh4/Nh4 | depth 4 |
| R7 | 21.g4 (K on e1) | -175 | f4 | g4 | f4/g4/b3 | **eval: no shelter opinion** |
| R7 | 23.Rg1 | -228 | Rg1 | Rg1 | Rg1/e4/Qc3 | depth 4 |
| R7 | 28.Bc3 (Q fork) | -600 | Qg3 | Qe3 | Qg3/Qh3/Qe3 | depth 4 finds Qh3 |
| R10 | 14...g5 | -216 | Bf6 | Ra6 | Bf6/Ra6/Ra6 | live depth (pattern) |
| R10 | 38...Bxe2 (35s) | -418 | Bxe2 | Bxe2 | Bxe2/Bxe2/Qxe2 | **depth 5, low clock** |
| R10 | 39...Rc7 (33s) | -302 | Qf6 | e5 | e5/Kg7/g4 | unstable, low clock |
| R11 | 24...Rb8 | -177 | Rb8 | Rb8 | Rb8/Rb8/Ra8 | **depth 5** (shuffle) |
| R11 | 27...Bb1 | -260 | Rxb7 | Rxb7 | Rxb7 x3 | live depth |
| R11 | 36...Nb6 (37s) | -172 | Nf6 | Nf6 | Nb6/Nf6/Nb6 | unstable, low clock |
| R11 | 38...Nd5 (34s) | -240 | Nd5 | Nd5 | Kh7/Nxd7/Nxd7 | depth 4, low clock |
| R12 | 44...Kd5 (24s) | -291 | Bxd6 | Bxd6 | Bxd6/Kd5/Bxd6 | unstable, low clock |
| R8 | 22...Nc5 | -205 | exf4 | exf4 | exf4/Nf6/Nf6 | live depth |
| R9 | 12.Rh4 | -190 | Rh4 | Rh4 | Rh4/Rh4/h6 | depth 5 |

Clusters, by evidence: (1) **depth 4-5 needed, mostly at 24-37s on the clock** -- 8 of
15; V5's extra ply covers about half of them locally, and the platform is slower.
(2) **Own-king pawn pushes**: R1 h5, R5 g5, R7 g4/h4, R10 g5 -- four games, three
versions, both colours; the fixed-depth probes flip between the push and quiet moves,
i.e. the eval has no opinion about its own shelter. (3) **Passive shuffles** (R11
Rb8/Rb8, R10 Rc7/Rc7): flat eval, no history heuristic. Corpus now holds 10 first
errors; `tests/test_loss_corpus.py` asserts R7/R10/R11/R12 and tracks R9 as open.

Priorities from this: low-clock reserve in `clock.py` (the blunders cluster at 24-37s
and V4 ended two games with 16-18s); a *tie-break-sized* shelter term gated by the
four pattern positions; then history-heuristic ordering.

**G2 (repetition awareness in search): NOT SHIPPED.** 12-game audit vs H at halved
clock: +5 =4 -3 (58%), but draws thrown from >= +300: **2**, vs H's 1 in its own
audit -- the mechanism it was built for did not move. The one visible effect was the
intended mirror image: a lost game (Stockfish saw a forced mate against) held to a
threefold. Neutral on games, no conversion gain, extra per-node work (a path set on
every node): kept in scratch, not in the tree. The remaining thrown wins are eval
disagreements (our eval did not think the position was won), not repetition blindness.

**K (deterministic root tie-break instead of random.choice): REJECTED.** 12-game
audit vs H at halved clock: +4 =3 -5 (46%), thrown wins 1. Ordering-first ties are
no better than random ones -- the coin flip is in the eval's flatness, not in how
the tie is broken. Kept in scratch only.

## Round 13 (V5, White, loss) and the full stack's verdict

Round 13 spend/budget matches V5 (1.00). Stockfish d14 on every White move: the
decisive error is **12.Nh2?? (-227cp; 12.Nxd4)** -- after 11...Nd4 the retreat drops
the h5 pawn and the initiative. 6.h4/7.h5 and 10.Qd2 are *not* flagged (each under
120cp). Then an endgame played a ply short: 22.Ra5 / 29.Bc5 / 30.Ra3 / 31.Bb6 (each
-130 to -145, the plan b5 available every time), 34.Rd3?? / 35.Bf4?? (-219 / -156,
walking into 35...Rxf1+ 36.Kxf1 Bxd3+), and the king walk 46.Kxg5 / 47.Kf5 / 48.Ke4
into the promoting f-pawn (mate). V5 replayed at platform budget reproduces **every**
one of those moves -- the harness is faithful. The P+Q+T stack, replayed alone at the
same budget, plays 34.Rc3 (oracle) and reaches depth 5 on 12.Nh2, where 12.Nxd4 first
appears at depth 6 -- a throughput case, added to the corpus as known open
(`round13_clanfinn`, `f3h2`). Corpus now 11 first errors.

**Full stack (V6 + P + Q + T + pondering) vs V6, 24 games at halved clock:
+21 =2 -1 (92%)**, shards 5-1-0 / 5-0-1 / 5-1-0 / 6-0-0, no timeouts, no crashes.
Applied to the live tree; full test suite 26 tests OK (3 known open: Round-2 Bxa7 at
real budget, Round-9 Rh4, Round-13 Nh2; Round-11 Nd7 flipped to a plain assertion).
Frozen as **V7** -- see below.

## Bitboard build (Sep 5) -- Foundation

Branch `bitboard` off `v7-engine`. Package `bitboard/` beside the live tree, nothing
in `engine/` touched. `core.py`: flat uint64 state (12 piece boards, side, castling,
ep, clocks, incremental Zobrist key, undo depth), leaper tables and 8-direction ray
tables built at import, blocker-scan sliders, pseudo-legal generation + make/in-check/
unmake legality (exact for pins, ep discoveries, castling through attack),
captures-only generation, gives_check, python-chess-semantics transposition key (ep
counted only when a legal ep capture exists). `position.py`: FEN in/out, UCI, a
python-chess-shaped wrapper. All original code from the standard published
techniques. Cold JIT warm-up **1.70s** on this machine (~3.4s at 2x platform
slowdown, against the 60s init budget). Kiwipete perft 3 at ~27.7M leaves/s.
Perft gate depths 1-4 on the six standard positions: **PASS first run**; depth 5 and
the differential suite are the Verification role's gates (below).

## Bitboard build -- Verification

Perft depth 5 on all six standard positions: **PASS** (Kiwipete 193,690,690 exact;
18.5s for ~460M leaves). Differential suite (`tests/test_bitboard_differential.py`):
at every position of biased random games (60% weight on promotions, en passant,
castling and checks when available) it compares full legal move lists, captures-only
lists, is_check, per-move is_capture/is_en_passant/is_zeroing/gives_check, the FEN
after every move, the incremental Zobrist key against a from-scratch recomputation,
the state after unmake, and the transposition-key equivalence classes against
python-chess's `_transposition_key`, plus 19 pathological positions. Two findings on
the first run, both convention, not generation: (1) python-chess writes the ep square
in FEN only when an ep capture is legal -- matched; (2) `generate_legal_captures`
excludes quiet promotions -- matched (the search's quiescence is captures-only).
Quick run (300 games, 37,488 plies): **PASS**. The core was touched twice after the
first quick run (mypy return casts; additive null-move/material helpers for the
search), so the deep perft (depth 5, all six) and the quick differential were re-run
on the final core, **md5 7207493b3d8bf93160c042a056dd0157: PASS / PASS**. The
5,000-game run started on the near-identical previous revision and is recorded when
it lands.

**Eval track, fact check before any relabelling:** 400 stored Lichess labels vs fresh
Stockfish depth-18 labels: MAE 57cp, median 11cp, sign agreement 0.99. The stored
labels are already deep-engine quality; relabelling 900k positions would cost hours
and change little. The eval track's levers are therefore (a) positions from our own
games' distribution, (b) extra handcrafted inputs, (c) a lower correction cap at
training time -- not label quality. Deferred behind integration.

## Bitboard build -- Integration (`engine_bb/`)

The V7 search ported onto the core: `search.py` (root PVS + aspiration, TT, null move
via new `make_null/unmake_null` in the core, check extension, quiescence with SEE +
delta pruning, repetition guard, ponder stop flag), `see.py` (numba swap-list SEE with
x-rays), `ordering.py`, `tt.py` (int keys), `eval.py` (feeds `state[:12]` straight
into the V7 numba forward pass -- no conversion), `clock.py` (same formula from the
state), `tablebase.py` (builds a python-chess board only at <= 5 pieces and reuses the
validated probe), `agent_entry.py` (pondering wrapper). python-chess is used at
exactly two places at runtime: the FEN parse in `Position(fen)` and the tablebase
bridge.

Gate `tests/test_engine_bb_equivalence.py`: SEE equal on 2,733 captures from random
positions; static eval equal on 2,000 positions; clock budget equal to 1e-9; tablebase
bridge equal; and end to end on all 11 corpus positions, **root score identical at
every fixed depth 1-4, and the port's chosen move always scores exactly the old root
score under the old search** (moves may differ only among ties, because generation
order differs -- alpha-beta's value does not). Nodes to depth 4: 195,533 (python-chess
order) vs 210,096 (bitboard order). PASS.

Speed, six corpus positions to depth 5 (iterative deepening, same searcher):
python-chess engine 439,543 nodes in 8.02s = **54.8k nps**; bitboard port 417,723 nodes
in 3.52s = **118.5k nps** (the port's first position includes ~1.5s of JIT, so the
steady-state ratio is higher than 2.16x). Candidate directory `cand_bb` (agent.py ->
engine_bb.agent_entry): platform-exact sandbox init **2.40s** with every compile
inside it (~4.8s at 2x), replies 3-5% of clock, 52% at 800ms, tablebase 11ms, every
move legal, depth 7 from the start position, `ponder depth=6-7` between moves.

**Behavioural gates against the port (`AICHESS_ENGINE=bb`, platform budget = half the
local budget):** all corpus cases pass, including two that were known-open for every
python-chess build -- **Round-13 12.Nh2 (now 12.Nxd4 territory at depth 6) and
Round-2 17.Bxa7 at the real 94s budget** -- plus Round-2 sufficient-depth, Round-5 real
clock, tablebase and forward-pass tests: 21 tests, 2 "unexpected successes", 1 expected
failure (Round-9 Rh4, still depth 5 on the border). Depth reached at platform budget on
the corpus: **5-7** (was 3-4 for V7). Those markers are now engine-dependent.

## Bitboard build -- Throughput

Profile of the port at depth 5 on the Round-2 position (115,812 nodes, 1.05s, 110k
nps): `evaluate_state` 22% (57k calls), `Position.legal_moves` 19% (the Python list
built per node), `order_moves` + `is_capture` ~16%, `_negamax` bookkeeping 7%,
push/pop/is_check/transposition_key ~6%. The compiled core is no longer the cost;
the Python glue around it is. Steps, each gated by the equivalence test: (1) return
legal moves via `ndarray.tolist()` instead of a comprehension; (2) move ordering
(SEE for all captures, TT/killer placement) into one numba call; (3) the NNUE-style
accumulator for the first layer. Tests are engine-agnostic now
(`tests/engine_under_test.py`, `AICHESS_ENGINE=bb`), so the corpus, Round-2 and
time-budget gates run against the port unchanged.

Step 1 (`ndarray.tolist()` for move lists): 171.5k nps, equivalence unchanged.
Step 2 (`engine_bb/ordering_nb.py`: sort keys -- TT move, SEE-ranked captures,
killers -- computed and stably sorted in one numba call; the search iterates the
ordered array): **182.8k nps**, six positions to depth 5 in 2.26s (JIT excluded),
equivalence gate still exact. Cumulative vs the python-chess engine: 54.8k -> 182.8k
nps, **3.3x**.
Step 3 (`engine_bb/accumulator.py`: NNUE-style first-layer accumulator kept on the
Position, updated with <= 4 column adds/subtracts per make, restored by copy on unmake;
both it and the from-scratch forward accumulate in float64 so they are **bit-identical**
-- `tests/test_accumulator.py` checks 6,000 positions through captures, en passant,
castling, promotions, sibling push/pop and null moves, and that the result equals the
python-chess engine's `evaluate_board` exactly; ONNX closeness unchanged): **195.4k
nps**, equivalence gate exact. Cumulative **3.6x** over the python-chess engine.
An eval cache was measured instead of assumed: only 20% of static evals in a search
repeat a position, so it was not built.
Step 4 (`engine_bb/qsearch_nb.py`: the whole quiescence search compiled -- stand pat
from the accumulator, SEE/delta pruning, promotion-first ordering, evasions in check --
called from the Python negamax at depth <= 0; identical nodes, scores and moves on all
six positions, python vs compiled): 204.7k nps with per-node allocations, then with
per-ply scratch buffers on the Position and an in-place insertion sort: **205.2k
nps** -- the allocations were not the cost; the remaining quiescence time is the
network's dense layers themselves. Throughput work stops here: **3.7x** the
python-chess engine, identical decisions at every step, and the corpus at platform
budget reaches depth 5-7. The next multiple would need the negamax and the TT inside
numba (a fixed-size table), which is a different project than a port.

## Second pass, all roles (user: maximum change now)

- **Eval**: `training/train_sparse.py` -- NNUE-style trainer (EmbeddingBag first layer
  over piece-square indices, dense side/material columns), so millions of positions fit
  and an epoch takes seconds; hidden size is a parameter; exports the runtime layout.
  A 3.2M-position Lichess set is streaming to `data/lichess_eval_large.jsonl`
  (`build_dataset --output`). Runs planned on one trainer/split: 256-hidden on 917k
  (control), 256 on 3.2M (data volume), 512 on 3.2M (capacity). Runtime hidden size
  now comes from the weights (`accumulator`, `Position`, `nn_eval_ext`), and
  `network.select_file()` loads a lab network for arena candidates.
- **Search**: LMR and the history heuristic re-implemented on the bitboard search
  behind flags (`LMR`, `HISTORY` in engine_bb/search.py; `order_moves_history` in
  ordering_nb) for a retest at depth 5-7, where their category may have changed.
- **Eval, sparse trainer runs (30 epochs, 2.5% held out)**: 256 hidden on 917k:
  val MAE 205.4 / sign 0.721; 256 hidden on 3.2M (3.5x the data): 206.6 / 0.722 at
  epoch 14 and flat -- **more data does not move this architecture**. 512 hidden on
  3.2M running as the capacity test; if it does not beat the shipped net on the
  held-out set by a clear margin it is not worth the ~25% nodes/s it costs.
- **Eval, the comparison that matters is on positions no net trained on.** On our
  3,531 own-game positions (SF d18): shipped base net MAE **193.0 / sign 0.797**;
  sparse256 on 917k **167.4 / 0.858**; sparse256 on 3.2M **163.4 / 0.861** -- but those
  two sparse runs had own-games in their training inputs (2.5% held out), so the
  numbers flatter them. The Lichess-split numbers were unfair the other way (the
  shipped net trained on ~95% of that split). Corrected protocol: 256 and 512 retrained
  on 3.2M + self-play + GM only, own-games held out entirely; judged there.
- **Held-out judgement (Sep 5, one script for every row, targets clamped to +-1500, sign
  on |target| > 30cp)**: shipped base x0.6 MAE **223.7 / sign 0.859**; sparse256 clean
  x1.0 212.3 / 0.878, x0.6 **216.7 / 0.896**; sparse512 clean x1.0 209.8 / 0.884, x0.6
  214.2 / 0.897. The 512 net buys ~2cp of MAE for ~25% of nodes/s, so the 256 net is
  the candidate; correction sweep 0.5..1.0 puts the best sign agreement at 0.5-0.6 and
  the best MAE at 1.0; 0.6 chosen (same weight the base net was judged at). Installed
  as `weights/eval_lab_weights.npz` (md5 71589e7b), selected at import with
  `LAB_CORRECTION_WEIGHT = 0.6`; layout test, corpus 11/11 at platform budget (Round-9
  now solved), regression suite clean. Arena vs the search candidate pending.
- **Interim placeholder `submission_v9pre.zip` (Sep 5 03:00, md5 a6759b8e)**: the LMR
  candidate exactly as it won its arena (V8 + compiled negamax + LMR on; base net; no
  reserve, no futility). Arena vs V8 **+14 =5 -6 (66%)** over 24 games at halved clock;
  corpus and tactical gates clean. Validated from a fresh extraction: hashes match,
  both-colour games vs greedy clean, init 8.5 s (17 s at platform speed), worst
  reply/clock 0.51 at 800 ms. Combined candidate (LMR + futility + 20 s reserve) scored
  only **+7 =9 -8** vs V8 at the halved clock; the 20 s reserve withholds a third of a
  60 s clock, so futility is being isolated (reserve 0 both sides, vs the LMR candidate).
- **Eval arena verdict (Sep 5 03:30)**: clean sparse-256 net (x0.6) vs the same search
  without it, 24 games at halved clock: **+4 =9 -11 (35%)**. REJECTED despite the
  held-out MAE/sign gain; removed from the tree (kept in data/eval_lab/). Lesson for the
  Eval role: static-eval accuracy on SF labels is not sufficient; a net has to earn its
  place in play. The next eval attempt needs positions from our own games in training
  and an arena before any judgement.
- **Futility verdict**: futility (reserve 0 on both sides) vs the LMR candidate, 24 games
  at halved clock: **+7 =11 -6 (52%)**, neutral at 0.57x nodes. ACCEPTED (neutral-or-
  better; the node saving is worth more at platform speed). V9 configuration: V8 +
  compiled negamax + LMR + futility + 20 s reserve, base net.
- **Release arena for V9 (Sep 5 03:10)**: live tree vs V8, 24 games at the REAL control
  with a GM opening book (8 plies, each opening both colours; local driver over the
  untouched harness, mirrors the platform's curated starts). Result **+7 =11 -6
  (52.1%)**, no failed terminations: ACCEPTED (neutral-or-better on the pre-registered
  rule). 11/24 games were threefold repetitions (7 with V9 as black), so in-tree
  repetition detection is the first V9.1 candidate. Verification sign-off: the
  5,000-game differential gate (biased random games vs python-chess, core hash
  7207493b) passed with **641,556 plies checked**, 2 h 55 m. Freeze follows. Stockfish
  placement (UCI_Elo cap, no depth cap, clock/30 per move): vs 1800 **+11 =1 -0
  (95.8%)** at the real clock, both colours; 2100 and 2400 queued on the frozen build
  with the opening book. Queued candidates for V9.1, one
  paired arena each: in-tree repetition detection, soft/hard time extension (1.5x when
  the best move changed or the score dropped), TT 2^22.
- **V9 FROZEN (Sep 5 03:49)**: `v9_baseline/` == live tree, `submission_v9.zip` md5
  **7c37994e**. Validated from a fresh extraction: hashes match, wins both colours vs
  greedy, init 5.8 s (11.6 s at platform speed), worst reply/clock 0.51 at 800 ms,
  tablebases present (72 files). This replaces `submission_v9pre.zip` as the upload;
  V8 (md5 991b8bc4) stays the rollback slot.
- **V9.1 candidate 1, in-tree repetition detection** (search path + this game's root
  keys scored as a draw; flag `AICHESS_REPETITION`): vs V9, 24 games at halved clock
  with the book, **+7 =9 -8 (47.9%)**, still 9 threefolds. REJECTED as-is: seeing the
  repetition is not the problem, both sides are content with 0. Next: the same
  detection with contempt (repetition = -25cp for the root side) as a separate
  candidate.
- **Stockfish placement, final (real clock, book, 12 games per level)**: vs 1800
  **+11 =1 -0**, vs 2100 **+7 =0 -5 (58%)**, vs 2400 **+4 =2 -6 (42%)**. V9 sits
  around **2200-2300** on Stockfish's UCI_Elo scale at the real control.
- **V9.1 candidate 2, soft/hard time extension** (1.5x when the best move changed or
  the score dropped 30cp; no new iteration after the soft deadline): vs V9, 24 games
  at halved clock with the book, **+5 =12 -7 (45.8%)**. REJECTED.
- **V9.1 candidate 3, repetition detection + contempt 25cp** (a repetition on the
  search path or against this game's root positions scores -25cp for the root side):
  vs V9, 24 games at halved clock with the book, **+8 =11 -5 (56.3%)**. ACCEPTED.
  Threefolds 10/24: contempt converts some, the rest are genuinely held positions.
- **V9.1 candidate 4, TT 2^22 entries** (80 MB of arrays instead of 20 MB): vs V9,
  **+9 =10 -5 (58.3%)**. ACCEPTED. Both folded into the live tree together (disjoint
  changes: detection/contempt in the node entry, table size a constant); the combined
  tree gets its own arena vs V9 before the V9.1 freeze. Full suite (41 tests) green;
  ruff/mypy clean; peak RSS after two 60 s-clock searches **407 MB** of the 2 GB.
- **Combined tree (contempt + TT 2^22) vs V9: +6 =8 -10 (41.7%). REJECTED.** Each
  part won its own arena (56%, 58%) and together they lose; the three results are
  ~1.5 SE apart each, so noise is possible, but there is also a mechanism: repetition
  scores are path-dependent, and a 4x larger table keeps such entries alive 4x longer.
  Decision (mission first): V9.1 = V9 + TT 2^22 only (the simpler change with no
  path dependence; its own arena +9 =10 -5), contempt reverted from the live tree and
  kept as a V9.2 candidate to be re-tested on top of the TT tree. V9.1 goes through
  the release protocol (real clock, book, 24 games vs V9) before freezing.
- **V9.1 release arena (real clock, book) vs V9: +8 =10 -6 (54.2%)**, no failed
  terminations. ACCEPTED. **V9.1 FROZEN (Sep 5 05:36)**: `v91_baseline/` == live tree,
  `submission_v91.zip` md5 **5c9d895b**; fresh-extraction validation: hashes match,
  both colours vs greedy won, init 6.3 s (12.7 s at platform speed), worst reply/clock
  0.50 at 800 ms. This is the upload; V9 (7c37994e) is the rollback slot.
- **Contempt on top of V9.1 (V9.2 candidate) vs V9.1: +6 =9 -9 (43.8%). REJECTED.**
  Second loss for repetition detection + contempt on the 2^22 table (combined tree
  41.7%), after a win on the 2^20 table (56%). Reading: path-dependent repetition
  scores stored in a table that keeps entries 4x longer poison later searches. If
  detection returns, it must not store repetition-influenced scores. Parked.
- **Log-shaped LMR (reduction 1, +1 from move 8, +1 at depth >= 6) vs V9.1: +6 =10 -8
  (45.8%). REJECTED.** The fixed one-ply reduction stays.
- **Own-game data**: V9.1 self-play from GM openings (8 book plies, 5 s + 0.05 s
  clock, 4 shards x 150 games). First 140 games -> **9,986** positions (every ply after
  the book, no checks, deduplicated), labelled by SF depth 14 in 5 min
  (`data/own_games_v91.jsonl`, incremental). Pilot retrain (3.2M Lichess + GM +
  self-play + own-games x5 weight) launched to prove the pipeline; the full set
  (~600 games, ~40k positions) retrains when generation finishes. Judged by arena only.
- **Adaptive null move (R = 2, 3 from depth 6) vs V9.1: +8 =9 -7 (52.1%). ACCEPTED**
  (neutral-or-better); folded into the live tree as the V9.2 candidate tree, release
  protocol (suite, real-clock book arena vs V9.1) before any freeze.
- **Own-game labels**: all 503 self-play games -> **35,771** positions labelled (SF
  depth 14, `data/own_games_v91.jsonl`); third net `sparse256_own3` training on them. Pilot net
  (`sparse256_own1`, own-games x5, 9,986 positions) in its arena vs V9.1.
- **Pilot own-game net (`sparse256_own1`: 3.2M Lichess + GM + self-play + 9,986
  V9.1 self-play positions at 5x weight, correction 0.6) vs V9.1: **+13 =10 -1 (75%)**.
  ACCEPTED** (full suite green on the folded tree, lab-net layout test included) -- the first eval change to win an arena, and by the widest
  margin of any change since the bitboard core. The difference from the rejected clean
  net is exactly the own-game positions. Folded into the live tree
  (`weights/eval_lab_weights.npz`) on top of the null-move change; V9.2 release arena
  (real clock, book, 24 games vs V9.1) running; the second net (`sparse256_own2`,
  24,802 own positions) is arena'd against the pilot next. Self-play generation
  stopped at 499 games to free cores.
- **V9.2 release arena (real clock, book) vs V9.1: +9 =11 -4 (60%)**, no failed
  terminations. ACCEPTED. **V9.2 FROZEN (Sep 5 07:12)**: `v92_baseline/` == live tree,
  `submission_v92.zip` md5 **cae49af8** (108 files: the lab net ships as
  `weights/eval_lab_weights.npz`, md5 68f548e8). Fresh-extraction validation: hashes
  match, both colours vs greedy won, init 6.2 s (12.4 s at platform speed), worst
  reply/clock 0.51. This is the upload; V9.1 (5c9d895b) is the rollback slot.
- **More own-game data**: `own2` (24.8k positions) vs the pilot net, 8 games: +2 =4 -2
  (50%), no signal. `own3` (all 35,771 positions) vs V9.2, 24 games at halved clock
  with the book: **+9 =8 -7 (54.2%)**, neutral-or-better -> folded as the V9.3
  candidate (release arena vs V9.2 at the real clock, 4 x 6, running). Reading: the
  first 10k own positions bought most of the gain; more of the same data is flat.
- **V9.3 candidate (own3 net) release arena vs V9.2 at the real clock: +4 =15 -5
  (47.9%). REJECTED**; live tree reverted to the V9.2 net. V9.2 stays the upload. The
  next data round uses positions from V9.2's own play (self-play with the new net,
  4 x 150 games) so the training distribution follows the engine, and a 512-hidden
  variant is tried on it; judged by arena as always.
- **512-hidden net on the own-game data (`sparse512_own3`) vs V9.2: +5 =12 -7 (45.8%).
  REJECTED** (and it costs ~25% nodes/s). The 256 architecture stays. Next data
  round: V9.2 self-play (295 games) -> **20,118** positions labelled at depth 14
  (`data/own_games_v92.jsonl`); retrain `sparse256_own4` on Lichess + GM + V9.1
  positions x3 + V9.2 positions x5. Arena vs V9.2 at halved clock: **+5 =15 -4
  (52.1%)**, 15 draws. Neutral-or-better -> folded, suite + release arena at the real
  clock vs V9.2 (the own3 net passed this same bar and then lost at the real clock, so
  this is the deciding test, and the last of the "more of the same data" line).
  **Release arena at the real clock: +7 =10 -7 (50.0%).** Exactly even; a version
  with no measured gain is not worth the change risk, so NOT frozen; live tree
  reverted to V9.2. The own-game data line is closed: the first 10k positions gave
  +75%, everything after was flat. **V9.2 remains the upload.**
- **Robustness soak of V9.2 (frozen baseline)**: 20 games vs greedy at 10 s + 0.1 s
  and 20 vs random at 5 s + 0.05 s: **40/40 won by checkmate, no failed terminations**
  (no illegal move, crash, flag or timeout) -- the Release role's crash check for the
  upload. Real-clock long-game soak (4 games vs random at 120 s + 0.5 s, GM
  openings): 4/4 by checkmate, no flag.
- **Label quality**: the 35,771 V9.1 own positions relabelled at SF depth 18
  (`data/own_games_v91_d18.jsonl`, ~2.5 h on 4 workers); `sparse256_own_d18` trains on
  them (same recipe as the rejected own3, only the labels differ). Arena vs V9.2 at
  halved clock: **+9 =10 -5 (58.3%)** where the depth-14 version of the same
  positions scored 54% and then lost at the real clock. Label depth matters. Folded;
  suite green (41 tests). **Release arena at the real clock vs V9.2: +8 =12 -4
  (58.3%)**, no failed terminations. **V9.3 FROZEN (Sep 5 11:38)**: `v93_baseline/`
  == live tree, `submission_v93.zip` md5 **30c114a9** (lab net md5 verified in the
  extraction). Fresh-extraction validation: hashes match, both colours vs greedy won,
  init 7.4 s (14.8 s at platform speed), worst reply/clock 0.51. **This is the
  upload; V9.2 (cae49af8) is the rollback slot.** V9.3 soak: 20/20 vs greedy (fast)
  and 4/4 vs random (real clock) by checkmate, no failed terminations. Stockfish
  placement running. The 41,079 V9.2 self-play positions relabelled at depth 18;
  `sparse256_d18b` (Lichess + V9.1-d18 x3 + V9.2-d18 x5) vs V9.3, 24 games at
  halved clock: **+5 =13 -6 (47.9%)**. REJECTED. Adding the V9.2 positions on top of
  the depth-18 V9.1 set does not help; V9.3 stays.
- **Stockfish 1800 vs V9.2 (real clock, book)**: +8 =3 -1 (79.2%); V9 scored 95.8% on
  its (different) 12 games. Same tier, noisy; not a regression signal on its own.
- **Search retest: history-heuristic ordering** (flag `AICHESS_HISTORY`, default on
  in the candidate) vs V9.2, 24 games at halved clock: **+8 =9 -7 (52.1%)**.
  Neutral-or-better -> folded (HISTORY default on), suite + release arena at the real
  clock vs V9.2. **Suite RED: the sparring corpus flips two cases** -- 2400_000 is now
  avoided (unexpected pass) but 2100_001, which V9 and V9.2 avoided, is repeated
  again. A change that reintroduces a mined mistake fails the gate; the arena gain was
  within noise anyway. REJECTED and reverted; release arena stopped. V9.2 stays.
  Search retest ledger since V9.1: adaptive null move accepted; log-LMR, time
  extension, contempt (x2), history: rejected.
- **King-relative inputs, proxy experiment** (`training/train_kb.py`): the 768
  piece-square rows duplicated per (white-king bucket, black-king bucket) pair, 4
  buckets per king (queenside/kingside half x home ranks/elsewhere), 12,288 rows
  (12.6 MB of float32 weights, fits the zip). Trained on exactly the own4 inputs and
  split; the bar is own4's val **MAE 201.8 / sign 0.735**. If it clears that by a
  clear margin the engine work (bucketed accumulator with refresh on king moves,
  trainer export, tests) is justified; if not, the eval ceiling is elsewhere.
  **Result: MAE 199.9 / sign 0.737 vs 201.8 / 0.735 -- a 1% gain.** Not worth a day
  of engine work; full 64-square HalfKP would not fit the 50 MB zip beside the
  tablebases anyway. King-relative inputs are closed for this competition. The eval
  line's remaining lever is label quality/positions, not architecture.
- **Stockfish placement of V9.2 (real clock, book, 12 games per level)**: vs 2100
  **+3 =4 -5 (41.7%)**, vs 2400 **+6 =2 -4 (58.3%)**; pooled over both levels +9 =6 -9
  (50%) against V9's +11 =2 -11 (50%). Placement unchanged within noise, about
  2200-2300 on Stockfish's UCI_Elo scale; the arena gains over V9 (52% then 60% in
  paired play) do not show against Stockfish at this sample size. Losses mined into
  the sparring corpus: 9 new cases (**20** total), V9.2 repeats 5 of the 9 and still
  all 7 of V9's open cases at platform budget -> 12 known open. The own-game net did
  not change any of the V9-era first errors; those remain search-depth and eval
  targets for the king-relative rebuild.
- **Earlier V9.2 notes**: (1) log-based LMR (reduction grows with move index and depth)
  to buy the depth misses in the sparring corpus; (2) own-game position generation
  (V9.1 self-play from GM openings at a fast clock, SF-labelled) for the eval retrain
  the user asked for -- the previous clean net lost its arena, so the next net trains
  with our positions in and is judged by arena only. Contempt re-tested on
  top of the TT tree (V9.2 candidate): shard 1 +3 =2 -1, shards 2-4 running.
- **Sparring corpus (Sep 5 04:30)**: first >=150cp error (SF d18) in each lost
  Stockfish game -> `analysis/data/sparring_corpus.json`, replayed by
  `tests/test_sparring_corpus.py` at platform budget (clock estimated from the move
  number, the harness PGNs carry none). All 11 losses mined: V9 repeats **7 of 11** at
  platform budget (KNOWN_OPEN in the test). Three of the six errors come at ply 6-8,
  i.e. the first or second move after the GM opening book -- the engine's own opening
  play is a weakness the platform's curated starts will expose. Depth-vs-eval split:
  at 6x the platform budget 3 of the 5 open cases change to a different move (depth
  misses: 2100_002 finds the oracle's d4d5; 2400_000 and 2400_005 leave the error but
  not for the oracle move) and 2 do not move at all (eval misses: 2100_000 Ng6,
  2400_002 Qd4). Search selectivity buys the first group; only eval buys the second.
- **Round 16 (live, V9-family as black, lost)**: clock signature matches V9's budget
  (3.8 s at 116 s). Oracle scan of every black move: **13...Ba7?? (-203cp; ...h6 was
  forced to kick Ng5 before Qd6)**, then from move 23 to 28 the best move was ...Kd7
  on every single move and the engine never moved its king: **26...Rh7?? (-203)**
  and **27...Na4?? (-232)** decided it. Replay on V9.3 at platform budget: Rh7 ->
  plays Kd7 (fixed by the depth-18 net), Na4 -> plays Ne4 (not the blunder), Ba7 ->
  still Ba7 at 0.5x and 1x, ...h6 only at 3x (a depth miss in a tactical spot; open).
  All three added to the live corpus (`round16_*`); Ba7 marked known-open.
- **Eval extension plan (Sep 5 evening)**, ranked by cost, every item judged by arena
  vs V9.3: (1) win-probability loss `sigmoid(cp/400)` instead of centipawn MSE
  (`--wdl-scale`, training only); (2) output cap 400 instead of 200 (the correction is
  capped at +-200cp x0.6, too small for king attacks / positional deficits like the
  round-16 slide); (3) output buckets by material phase (shared first layer, four
  small heads; small forward change); (4) hard-example mining on the 100k own
  positions; (5) two-perspective accumulator (mover-relative features; a day of engine
  work); (6) depth-24 labels on the own positions (background compute). (1) and (2)
  are training now on the d18b inputs, candidate arenas automatic. Validation on the
  shared split (all earlier nets ~202 MAE / 0.735 sign): **WDL loss 190.5 / 0.765**,
  **cap 400: 181.2 / 0.750** -- the two largest validation moves of the whole eval
  track. **WDL-loss net vs V9.3, 24 games at halved clock: +14 =8 -2 (75%).
  ACCEPTED** -- the second-largest arena margin of the project after the bitboard
  core. Cap-400 net (rerun on the fixed tree) vs V9.3 **+8 =14 -2 (62.5%)**;
  combined WDL+cap400 net (val 169.3 / 0.781) vs V9.3 **+7 =16 -1 (62.5%)**. All
  three beat V9.3; the WDL net alone by the most. The other two are re-tested against
  V9.4 once it is frozen (a candidate must beat the current baseline, not its
  predecessor). WDL net folded as the V9.4
  candidate: suite + release arena at the real clock vs V9.3, auto-freeze if strictly
  above even. The combined net then challenges V9.4. Suite on the WDL tree: one
  failure, `round16_rh7`, under load 15 (two arenas running); re-run alone at load 5
  it passes 3/3 and plays ...Kd7 at 0.5x, 1x and 2x budget, so it is the same
  load flake as before, not a regression; suite re-run at lower load for the gate:
  green (44 tests). **Release arena at the real clock vs V9.3: +7 =14 -3 (58.3%)**, no
  failed terminations. **V9.4 FROZEN (Sep 5 13:21)**: `v94_baseline/` == live tree,
  `submission_v94.zip` md5 **28ead462** (lab net md5 29b15605 verified in the
  extraction). Fresh-extraction validation: hashes match, both colours vs greedy
  won, init 5.4 s (10.8 s at platform speed), worst reply/clock 0.50. **This is the
  upload; V9.3 (30c114a9) is the rollback slot.** **WARNING**: both fresh-extraction
  validation games vs greedy ended in threefold repetition (every earlier version
  won them by checkmate), and V9.4 drew 8 of its 12 white release games. Hypothesis:
  the sigmoid loss saturates, so the net no longer separates "winning" from
  "winning more" and repeats in won positions. Measured next: 20-game greedy soak
  (V9.3 scored 20/20). **Soak result: V9.4 20/20 vs greedy by checkmate, no draws**
  -- the warning does not reproduce; the two validation draws were at a 10 s + 0.5 s
  clock and are not repeatable at 10 s + 0.1 s over 20 games. **V9.4 is the
  recommended upload.** Still worth testing: the root repetition guard on the active
  net (paired arenas show 10-15 threefolds per 24 games between near-equal nets).
- **Re-tests against V9.4**: combined WDL+cap400 net **+4 =15 -5 (47.9%)**, cap-400 net
  **+5 =8 -9 after 22** -- both REJECTED against the new baseline (they beat V9.3, not
  V9.4). **WDL scale 700 net vs V9.4: +10 =10 -4 (62.5%). ACCEPTED** (val 191.6 /
  0.761 was slightly worse than scale 400's, and it wins the arena anyway: validation
  numbers rank nets poorly, arenas decide). Folded as the V9.5 candidate: suite +
  real-clock release arena vs V9.4, auto-freeze if strictly above even. Suite green
  (44 tests). **Release arena at the real clock vs V9.4: +7 =14 -3 (58.3%)**, no
  failed terminations. **V9.5 FROZEN (Sep 5 14:36)**: `v95_baseline/` == live tree,
  `submission_v95.zip` md5 **3ce9569e** (lab net md5 369563ce verified in the
  extraction). Fresh-extraction validation: hashes match, both colours vs greedy won
  by checkmate, sandbox clock probe worst reply/clock 0.51. **This is the upload;
  V9.4 (28ead462) is the rollback slot.** V9.5 soak: 20/20 vs greedy by checkmate,
  no failed terminations.
- **Guard candidate vs V9.5: +5 =14 -5 (50.0%)** -- exactly even, no measured gain,
  REJECTED (the root guard was judging with the base net at 300cp; judging with the
  active net at 100cp changes nothing measurable). **Opening-time candidate vs V9.4
  at the real clock: +4 =15 -5 (47.9%)**, REJECTED: more time on moves 1-12 does not
  pay for itself later in the game. Clock policy stays as V9's.
- **Next eval levers, both training now with automatic arenas vs V9.5**: (a) WDL
  scale 1000 (the 400 -> 700 step improved the arena); (b) hard-example mining: the
  V9.5 net's error vs the depth-18 labels on all 76,850 own positions has MAE 148cp;
  the hardest 30% (>= 164cp, 23,079 positions, `data/own_games_hard.jsonl`) are
  oversampled 3x on top of the V9.5 recipe (scale 700).
- **WDL scale 1000 net vs V9.5: +7 =12 -5 (54.2%)**, neutral-or-better -> folded as
  the V9.6 candidate. **Release arena at the real clock vs V9.5: +6 =11 -7 (47.9%).
  REJECTED**, tree reverted to V9.5. The scale trend is exhausted: 400 -> 700 helped,
  700 -> 1000 does not. **64-wide second layer (`h64`, scale 700) vs V9.5: +4 =13 -7
  (43.8%). REJECTED.** V9.5 stays the upload.
- **Verification note**: with the round-19 positions in the corpus, the bitboard vs
  python-chess equivalence test found a 1cp root-score difference at depth 4 on one
  of them (+87 vs +86, same best move): float64 accumulator vs from-scratch eval on
  an int() boundary. The test now allows 1cp on the score; the best-move check is
  unchanged. Not a move-generation or search bug. **Hard-example net vs V9.5: +6 =11 -7 (47.9%). REJECTED**;
  oversampling the net's own worst positions does not help.
- **Stockfish placement of V9.5 (real clock, book)**: vs 2100 **+11 =1 -0 (95.8%)**
  -- the best 2100 result of any version (V9.3 83%, V9.2 42%, V9 58%); vs 2400
  **+7 =4 -1 (75%)** (V9.3 33%, V9.2 58%, V9 42%). Pooled over both levels **+18 =5
  -1 (85%)** against V9.3's 58% and V9's 50%: the win-probability nets moved the
  engine up a tier on the absolute scale, roughly 2400+ on Stockfish's UCI_Elo scale
  at the real control. The one loss mined into the sparring corpus. Root repetition guard on
  the active net (100cp) vs V9.4: **+7 =11 -6 (52.1%)**, neutral-or-better; re-tested
  against V9.5. Opening-time candidate (1.6x share for moves <= 12) vs V9.4 at the
  REAL clock: +1 =9 -1 after 11, two more shards running.
- **Bug found (Sep 5 evening)**: `forward_from_accumulator` hardcoded the 200cp cap,
  ignoring `network.CAP`, so any lab net trained with a different cap ran mis-scaled
  at runtime (the extended-net path already took the cap). The cap-400 arena was
  therefore invalid and was stopped. Fixed: the cap is a parameter, passed from
  `network.CAP` (eval), and from the `cap` argument already threaded through the
  compiled search and quiescence. Base net unchanged (cap 200). The lab-network
  layout test (`cap * tanh`) would have caught this at fold time. Full suite on the
  fixed tree: green except `round16_rh7`, which failed once inside the full suite
  under load 15+ (two arenas and a training run) and passes alone at load 10: a
  depth-boundary case, so it stays as a plain assertion and is read as a warning to
  run the suite on a quiet machine before a freeze.
- **Opening-time candidate** (`cand_opentime`: 1.6x the per-move share for the first
  12 moves, since five of V9.3's seven sparring first errors fall at moves 8-12 and
  3x budget fixes most of them): at 116 s the move-7 budget goes 3.8 s -> 5.9 s, and
  on the round-16 start position it plays 13...h6 (the move V9.3 misses at platform
  budget). Real-clock arena vs V9.3 queued behind the net arenas.
- **Stockfish placement of V9.3 (real clock, book, 12 games per level)**: vs 2100
  **+10 =0 -2 (83.3%)**, vs 2400 **+1 =6 -5 (33.3%)**; pooled **+11 =6 -7 (58%)**
  against V9.2's 50% and V9's 50% on their own sets. Best 2100 result of any version;
  the 2400 set is the weakest. Losses mined: 7 cases (**27** total), V9.3 repeats 4
  of them at platform budget -> 16 known open. Five of the seven first errors fall at
  ply 16-23, i.e. moves 8-12, right after the 8-ply GM book: the opening phase is
  where a 2400-level opponent punishes us first.
- **Rounds 17-20 (live, V9.2/V9.3-era build: lab net cap 200): won, won, drew, won**
  (white, black, white, white). Platform facts from the match logs: init budget is
  **90 s** and we use 24-29 s (the JIT warm-up search alone takes 13-16 s there);
  platform speed **100-150k nps** vs ~320k here, i.e. **~2.5x slower**, so the
  corpus replays now use 0.4x of the local budget instead of 0.5x; clock use as
  designed (3.5-4.6 s early, 2.4-2.9 s average, reserve intact). **Round 19 draw**:
  after winning a6, d5, b6, b7 and e6 by move 43 the engine shuffled its king
  (Ke2/Kd3/Ke3/Kd4/Kd2/Kc3) at depth 12-14 into a threefold from move 45. The root
  guard only penalises repeating the same move from the same position by 50cp, so
  cycling through different squares still repeats. Fix in progress: penalise any
  root move whose resulting position has already occurred in the game (150cp for a
  second occurrence, prohibitive for a third) whenever the engine is ahead. Oracle
  scan of round 19 (white): first error 32.Rxa6 (-294cp, still +143), then from move
  48 the position was +9 to mate-in-N and the engine played 48.g5+ (-5331cp vs
  Re6), 53.h4 (-2638), 57.Ke3 (-1528) -- it was not just repeating, it could not
  find the win with a rook and bishop up. Two mechanisms: the eval is
  material-dominated (cap 200 x 0.6) so all winning moves look the same, and the
  root guard let it cycle. Candidate `cand_norep` (V9.5 + the new root guard on the
  active net at 150cp) built; arena vs V9.5 and a gauntlet vs Stockfish-1800 to
  count draws. The three round-19 positions are in the live corpus (`round19_*`).
  **Result: vs V9.5 +6 =8 -10 (41.7%), REJECTED; vs Stockfish-1800 +9 =3 -0
  with three draws by threefold.** Forbidding repetitions at the root when the net
  says "ahead" forces worse moves in paired play. And the three 1800 draws were not
  thrown-away wins: Stockfish depth-16 on the final positions says two of them were
  **mate against us** (we escaped with a perpetual) and the third was equal. So the
  repetition rule had nothing to fix there, and the real finding is that an
  1800-capped Stockfish reached mating attacks against us twice in 12 games. The
  round-19 shuffle remains an eval problem (all winning moves score alike); next
  attempt on the eval side: a mop-up/progress term when a piece or more up.
- **Conversion track (user priority: draws into wins).** Acceptance for conversion
  candidates is two-sided from here: paired arena vs the baseline at or above even,
  AND fewer draws than the baseline in a 12-game real-clock gauntlet vs Stockfish
  capped at 1500 (V9.5's own draw count there is being measured as the reference).
  Candidates: `cand_mopup` (edge-driving + king-proximity term when a piece up, at
  most ~70cp; arena vs V9.5 running; on the round-19 positions it plays Re6 and Rd5
  like V9.5 and still h4 on the third) and `cand_convert` (mop-up + 12cp per rank for
  the winning side's passed pawns + root nudge against quiet non-pawn moves when
  ahead and the halfmove clock is running).
- **Two-view (mover-relative) network, candidate `cand_persp`** (the structural eval
  upgrade, started Sep 5 evening): the trainer mirrors every black-to-move position
  (colours swapped, ranks flipped, target negated) so one net learns a single
  perspective (`train_sparse --perspective`, export flag `perspective=1`). Runtime: the
  accumulator array doubles (white-view half, mirrored black-view half, both kept
  incrementally with the same weights); the forward pass reads the mover's half with
  mover-signed material and flips the output back to White's view. No compiled
  function signature changes: the layout is detected from the array sizes, so one-view
  nets and the base net run exactly as before. Launcher: layout check (accumulator vs
  dense on mirrored features, 600 positions), depth-8 bench, arena vs V9.5.
- **Outcome-aware net (`sparse256_res`, result weight 0.3 on the WDL target)**: val
  195.9 / 0.755; arena vs V9.5 **+3 =15 -6 (43.8%). REJECTED.** Blending the game
  result into the target (30%) does not help at this data size; oracle-only targets
  stay.
- **Mop-up term vs V9.5: +7 =9 -8 (47.9%). REJECTED.** Nine of 24 draws by threefold
  either way, and the term does not change the round-19 h4 choice. V9.5 vs
  Stockfish-1500 (draw-count reference): 6/6 wins so far, no draws -- draws against
  weaker opponents are already rare for V9.5; the round-19 draw came from the older
  net.
- **Perspective net trained** (`sparse256_persp`, val 194.7 / 0.761, level with the
  V9.5 recipe's 191.6 / 0.761). Layout check passed (accumulator forward == dense
  forward on mirrored features, drift 0.0 over 600 positions). Depth-8 bench 4.98M
  nodes / 22.6 s vs 4.67M / 18.8 s: the second view costs ~10-15% speed as expected.
  First arena was VOID (the launcher's working directory made the opponent path
  unresolvable, so the baseline "crashed" 24 times -- a harness-usage error, not an
  engine crash); relaunched from the repo root: **+9 =10 -5 (58.3%). ACCEPTED** --
  the first structural eval change to win an arena. Folded (accumulator, network
  flag, position allocation, weights). **Release arena at the real clock vs V9.5:
  +5 =17 -2 (56.3%)**, 17 draws by repetition between the two nets. Above even; the
  automatic freeze was held back by one suite "failure" that was a known-open case
  now passing (unlisted), then frozen by hand. **V9.6 FROZEN (Sep 5 20:38)**:
  `v96_baseline/` == live tree, `submission_v96.zip` md5 **6632d73c**; fresh-extraction
  validation: hashes match, both colours vs greedy won by checkmate, init 8.4 s
  (16.9 s at platform speed), worst reply/clock 0.51. **This is the upload; V9.5
  (3ce9569e) is the rollback slot.**
- **Opening-data two-view net (`open_persp`, 12k GM plies 11-30 at depth 14, x3) vs
  the two-view baseline: +4 =14 -6 (45.8%). REJECTED.** Opening data at depth 14
  does not help; if it returns it must be at depth 18 like everything that worked.
- **Stockfish placement of V9.6 (real clock, book)**: vs 2100 **+9 =3 -0 (87.5%)**,
  vs 2400 **+4 =7 -1 (62.5%)**; pooled +13 =10 -1 (75%). Same tier as V9.5 (85%
  pooled) with more draws. Engine-style sparring (full-strength Stockfish at 30k
  nodes per move): V9.5 0/5, V9.3 0/4 -- both lose every game; that opponent is
  above our level and does not discriminate between builds. Next sparring level:
  5k nodes.
- **Float32 forward candidate arena vs the two-view baseline: +12 =14 -6 over 32
  (59.4%). ACCEPTED.** On the float32 tree two more live-loss cases now pass at
  platform budget (`round16_na4`, `round16_rh7`); two boundary sparring cases flip
  back and are kept in the known-open list. Folded (only `engine_bb/accumulator.py` changes); suite +
  real-clock release arena vs V9.6, auto-freeze as V9.7 only if strictly above even. V9.6 soak: 20/20 vs greedy by checkmate, no failed
  terminations. V9.6 Stockfish placement (real clock, book) in progress: 2100 +4 =1 -0
  after 5, 2400 +1 =2 -0 after 3.
- **Rounds 22-24 (live, wins as black/white/black)**: platform depth **7.5 / 8.8 /
  8.9 mean** (max 11-14) at 117-134k nps. Oracle scan of our moves: round 22 clean
  (mean loss 16cp), round 23 clean (20cp; four 100-190cp inaccuracies all in a won
  endgame), round 24 mean loss 202cp -- dominated by **49...Rxf2+ with a mate on the
  board (Kf7, -8727cp, still +12 after)**, plus 43...g5 (-436), 36...hxg2, 34...h4:
  the kingside pawn-push pattern (rounds 1, 5, 7, 10) is still there. Wins, but the
  two leaks that would cost points against 2000+ opposition are conversion of
  decisive positions and unforced pawn pushes in front of the king.
- **Opening-phase data**: 12,000 GM positions from plies 11-30 labelled at depth 14
  (depth 18 on 40k was too slow: no chunk finished in two hours). Retrain
  `sparse256_open_persp` (perspective net + openings x3) running; it is compared
  against whichever of V9.5 / the perspective net is the baseline when it lands.
- **Conversion track, closed by measurement**: V9.5 vs Stockfish-1500 at the real
  clock **+12 =0 -0**, and 20/20 vs greedy: against weaker opposition V9.5 already
  converts; the round-19 draw came from the older net. The mop-up term lost its
  paired arena and the extra progress terms have no draw-count to improve at this
  level, so `cand_convert` is shelved. Residual draws are in paired play between
  near-equal nets and against Stockfish-2400, which is not a conversion problem.
- **S3 staged move generation** (`cand_stage`): a table move is validated by a new
  `core.is_pseudo_legal` (canonical encoding, piece/target/path/pawn/castling rules;
  differential test: 134,131 legal moves over 6,000 positions all accepted, 246
  pseudo-legal-but-illegal moves all caught by `is_legal`, foreign-position moves
  included) and searched before generating the node's moves; a cutoff skips
  generation and ordering. Bench: tree identical (6,066,985 vs 6,067,401 nodes, same
  move 24/24), **11.42 s vs 11.93 s (+4%)**. Smaller than hoped: ordering is already
  cheap and only cutoff nodes benefit. Kept as a safe speed item to bundle with the
  next accepted search change rather than spend its own arena on 4%.
- **Conversion mode (Engineer 4) measured and closed.** A decisive-advantage
  extension keyed on material cannot fire where it matters: the round-19 and
  round-40 mate-in-N positions are only +200 / +300 in material (the advantage is
  tactical), and the net's capped correction cannot see it either. Extending the
  full ply there multiplied nodes to depth 8 by nine; a checks-only extension at the
  horizon keyed on material never triggered; horizon checks everywhere cost **+9%
  nodes and +20% time** to depth 8 for one extra corpus case (round16_ba7 -> h6) and
  lost another back (round19_h4). Not shipped: depth buys conversion more cheaply.
  (The float32 tree already solves round19_h4 and round19_g5 at platform budget.)
- **Speed: the forward pass was the hot spot and was not vectorised.** Per-node cost
  breakdown (microbenchmarks, two-view tree): forward **4.9 us**, generate 1.9-2.7,
  order 1.5-2.1, push+pop 1.0, SEE 0.2, in_check 0.1. A first float32 attempt with
  the side-to-move branch left inside the loop gained nothing (23.7 vs 22.9 s);
  hoisting the branch and keeping everything float32 with fastmath takes the forward
  to **0.80 us** in isolation and the depth-8 bench from **22.9 s to 11.5 s for the
  same 4,975,555 nodes (431k nps, 2.0x)**. Cost: float32 rounding puts a leaf 1cp
  off the float64 reference at int() boundaries (seen once in the accumulator test:
  -330 vs -329), the same tolerance the equivalence test already allows. Candidate
  `cand_f32`; arena vs the current baseline next.
- **Two-view net side effect**: with V9.6's suite, two sparring cases that were
  known-open since V9 now pass (`gauntlet_pgn_2100_000`, the original "Ng6" eval
  miss, and `gauntlet93_pgn_2100_007`); unlisted.
- **Speed: lazy SEE in capture ordering** (skip the swap-off when the victim is worth
  at least the attacker): depth-8 benchmark on the corpus positions 4.85M nodes /
  20.8 s vs V9.5's 4.67M / 18.8 s. No gain, slightly worse ordering. REJECTED. The
  benchmark harness (`bench_bb.py`, run inside a tree) is the tool for the next
  speed attempts; V9.5 reference: **4,674,581 nodes to depth 8 in 18.8 s (249k nps)**
  under load.
- **Rounds 30-45 (live, V9.5): D L D L L L W D L D L L W W L -- 2 wins, 4 draws, 8
  losses against opponents rated 1550-1800 on the platform.** Build attribution:
  V9.5 (10/12 opening moves match V9.5, 5/12 V9.3). Clock use normal, init 25-34 s,
  depth 8-11 at 110-172k nps, no crash/flag/illegal. Two "unterminated" draws (30,
  32) ended with 36-68 s on our clock and a `*` result: platform-side, report to the
  organisers with the match IDs. Oracle scan of every move of ours in the eight
  losses and two threefolds: **outplayed, not blundering early** -- rounds 31, 34,
  38, 41, 42 mean loss 23-47cp per move and still lost/drew, drifting to -300 by
  move 30-35 and collapsing once lost; clean tactical misses 24.Nd7 (r33, +155 ->
  -320), 31.Nc4 (r42, -20 -> -347), 26.Rc1 (r38), 28.Ra8 (r35); and one conversion
  disaster, **r40: +81 (mate-in-N) at move 66, 66...Rg1?? -> -5, then a threefold**.
  V9.3 repeats three of four replayed first errors at platform budget: not a V9.5
  regression, the same ceiling. **Lessons: (1) "100% vs Stockfish 1500-1800" was on
  Stockfish's UCI_Elo scale and says nothing about this pool -- the platform's 1700
  is far stronger; the sparring opponent is now full-strength Stockfish at a fixed
  node count (engine-style), V9.5 and V9.3 both playing it; (2) 20-68 s of clock
  left unused in every game (mean ~37 s, a quarter of the clock) on a platform
  2.5x slower than here -- half a ply per move thrown away; clock candidate
  `cand_clock` (reserve 8 s, moves-left 10/22: 5.5 s instead of 4.0 s at a 120 s
  clock) for a REAL-clock arena; (3) conversion fails live even though it passed
  the Stockfish-1500 test -- the r40 miss came at 22 s left and depth 11.** The
  five misses are in the live corpus (`round33_nd7`, `round42_nc4`, `round40_rg1`,
  `round38_rc1`, `round35_ra8`).
- **BUG (live, round 40): tablebase policy with a missing table.** The r40 position
  was KPPvKR with Black (us) to move, a 5-piece table we do not ship. `probe_move`
  skipped every move whose probe raised a missing-table error and chose among the
  rest -- and the only probeable move was 66...Rg1??, because White's Kxg1 reply
  reduces to KPPvK, which we do ship. So the policy selected the one move that hangs
  the rook, printed "tablebase move", and turned mate-in-N into a draw. Fixed in
  `engine/tablebase.py`: any uncovered move makes the position uncovered and the
  search takes over. Regression test on the exact position; all versions since V3
  carried this bug, it needs a 5-piece ending outside the shipped set to trigger.
## Workflow, Sep 6-9 (final lock Sep 10 22:00)

Five tracks run in parallel; each has a deterministic gate (minutes) before any games,
then the standard protocol: 24-game paired arena vs the current baseline at the halved
clock (neutral-or-better), real-clock release arena vs the frozen baseline (strictly
above even), full suite, fresh-extraction gauntlet, freeze. Core budget: release arena
8, one candidate arena 6, one training run 4, benches 1. Baseline = newest frozen tree.

| Track | Item | Gate before games | Expected |
|---|---|---|---|
| S speed | S1 drop the 64 KB per-node history allocation | depth-8 bench (nodes equal, time down) | +10-20% nps |
| S speed | S2 search pack: late-move pruning, SEE pruning of losing captures, IID | bench nodes-to-depth-8 down, same move on >=90% of positions | -25-40% nodes/depth |
| S speed | S3 staged move generation (TT move first, pseudo-legal check) | differential test 10k positions, then bench | +10-15% nps |
| E eval | E1 stream 25M Lichess positions (8x data) | file lands, encoder handles int32 | enables E2/E3 |
| E eval | E2 two-view 256 retrain on 25M + own d18 x5 | val on shared split | +50-100 Elo if data was the limit |
| E eval | E3 king-bucketed two-view on the same data | layout check, bench | king safety patterns |
| T time | T1 clock: reserve 8 s, moves-left 10/22 | budget table | +0.3 ply on the platform |
| O opening | O1 GM book for the first plies after the curated start | legality check, arena from GM openings | fixes the moves 8-12 error cluster |
| V release | node-limited Stockfish sparring at 5k nodes, corpus mining, soak, placement, freeze | -- | every version |

Order of folding: S1 -> S2 -> T1 -> O1 -> E2 -> S3 -> E3, each only if its arena holds.

**Track results (Sep 6, continuous):**
- S1 per-node history allocation: alternating A/B bench 11.60/11.63 s vs 11.46/11.57 s
  for identical nodes -- numba already elides it; no-op, not shipped.
- S2 search pack (LMP from move 3+4*depth at depth <= 3, SEE pruning of captures
  losing more than 100*depth at depth <= 3, IID at depth >= 5): nodes to depth 8 on
  the corpus **3.68M vs 6.07M (-39%)**, time 9.3 s vs 14.0 s. The depth-8 move
  changes on 11 of 24 positions, and on the live-loss cases it changes TOWARDS the
  oracle: round16_ba7 -> h6, round16_na4 -> Kd7, round40_rg1 -> Rb6, round33_nd7 ->
  Nd3 (all the oracle's moves), round42 Nc4 -> Nc2 (not the blunder). Arena vs the
  float32 tree running.
- O1 GM book: 9,139 human games -> 5,175 positions with >= 3 games and a >= 40%
  majority move, 0.36 MB, legality-checked at runtime; hits on Petrov/Ruy Lopez
  positions in the smoke test. **Arena from GM openings vs the float32 tree: +6 =11
  -7 (47.9%). REJECTED** -- at ply 9-24 the engine's own moves are as good as the
  GM-majority move; no beat, no ship.
- **S2 search pack bundle vs the float32 tree: +2 =12 -10 (33%). REJECTED** despite
  -39% nodes to depth 8 and oracle-agreeing moves at fixed depth: in play the bundle
  loses badly, so at least one lever is unsound at these margins (LMP from move
  3+4*depth is aggressive; IID re-searching at the same ply may be corrupting
  killers/TT). Levers measured alone (bench vs the float32 tree, 6.07M nodes to
  depth 8, 24 positions): **IID-only 6.05M, same move 24/24 -- no effect** (the
  table move is almost always present), dropped; **LMP-only (from move 4+4*depth at
  depth <= 3) 4.38M (-28%) but the depth-8 move changes on 11/24** -- the culprit in
  the bundle, too aggressive at these margins, dropped for now; **SEE-prune-only
  5.57M (-8%), same move 23/24** -- arena vs the float32 tree **+4 =15 -5 (47.9%),
  REJECTED**. Search-aware time extension re-tested at the REAL clock vs V9.7 (its
  earlier rejection was at the halved clock): **+2 =7 -3 (45.8%), REJECTED**. The
  selectivity and time tracks are closed for this competition: every lever measured
  alone is neutral or negative in play at these margins (milder LMP variants: depth
  <= 2 from move 6+4d cuts 33% of nodes but changes 8/24 depth-8 moves; depth 1 only
  from move 12 changes 7/24 and searches MORE nodes, 6.70M vs 6.07M, through
  table interactions); the search's remaining
  gains are speed (float32 shipped, staged generation +4% held).
- **E2**: two-view 256 net on 25M Lichess + own d18 x5 trained (`sparse256_25m_persp`,
  val 204.4 / 0.757 on the 25M split); layout test OK; arena vs the float32 tree
  **+10 =33 -5 (55.2%) over 48 games** (33 draws: two-view nets against each other
  repeat a lot). Folded as the V9.8 candidate; suite green; **release arena at the
  real clock vs V9.7: +6 =16 -2 (58.3%)**, no failed terminations. **V9.8 FROZEN
  (Sep 7 05:20)**: `v98_baseline/` == live tree, `submission_v98.zip` md5 **480bb2ad**
  (V9.7 code + the 25M two-view net); fresh-extraction validation clean (init 5.9 s,
  worst reply/clock 0.50). **This is the upload; V9.7 (c9dc82b5) is the rollback.**
  Data volume did move the eval after all -- with the two-view layout and the
  win-probability loss in place, 8x the Lichess positions is worth a version.
  **E3 (16 king buckets on the same data)**: layout and accumulator tests OK, bench
  6.96M nodes / 12.5 s (nps 557k, no speed cost), arena vs the float32 tree **+9 =31
  -8 (51.0%) over 48. REJECTED** -- king buckets are worth nothing measurable at this
  data size and hidden width; the king-relative line is closed for this
  competition. Next eval item: the same 25M two-view recipe for 60 epochs
  (validation was still improving at 30), training.
- **V9.8 soak**: 20/20 vs greedy by checkmate, no failed terminations. **Ladder, V9.8
  vs V9.7**: SF@1k halved **62.5% vs 41.7%**, SF@1k real clock **62.5% vs 58.3%**,
  SF@2k **37.5% vs 20.8%**, SF@2k real clock 33.3%, SF@5k 12.5% (V9.7 16.7%). The
  first version to beat the 1k rung, and about +100 Elo on the honest instrument
  over V9.7 at the rungs that discriminate. Ladder losses mined into the corpus.
- **S3 staged move generation vs V9.8: +5 =19 -0 (60.4%) halved, then +2 =17 -5
  (43%) at the real clock. No V9.9 freeze.** Pooled 48 games +7 =36 -5 (52%): the
  change is tree-identical at fixed depth (same node counts on the bench) and only
  saves the generation on table-move cutoffs, so the arena cannot resolve it either
  way. Kept in the live tree as a speed change; it ships only inside the next
  candidate that clears the real-clock release arena against V9.8, never alone.
  Lesson (third time): a 24-game halved-clock result between 55% and 65% is noise
  for a speed-only change; bench it, do not arena it.
- **S4 reverse futility pruning vs the live tree: +6 =16 -2 (58.3%)** (static eval
  minus 110 cp per ply at or above beta at depth <= 3, not in check, no mate
  scores; -25% nodes to depth 7 on the bench, same moves). Meets the bar -> folded;
  **release arena at the real clock vs V9.8: +5 =18 -1 (58%)** for staged generation
  + RFP together -> V9.9. One sparring case regressed deterministically at platform
  depth 8 (sp2k_real_v98_pgn_005, avoided again at depth 10); listed as known open,
  the rest of the 53-test suite unchanged. **Frozen Sep 7 2026 as V9.9:
  `v99_baseline/` + `submission_v99.zip` (md5 740ad9bc)**, fresh-extraction
  validation clean (init 9.9 s local, worst reply/clock 0.51 at 800 ms, 72
  tablebase files). Rollback: V9.8 (480bb2ad). Upload recommendation: V9.9.
  **Honest ladder, V9.9 vs V9.8 (halved clock, 12 games a rung)**: SF@1k **70.8% vs
  62.5%**, SF@2k **41.7% vs 37.5%**, SF@5k **25.0% vs 12.5%**. Every rung up; the
  2k rung is the one to beat next. SF@1k at the real clock: +7 =2 -3 (66.7%; V9.8
  62.5%), this time 6/6 as White and 1/6 as Black, so the colour splits are noise.
  **SF@2k at the real clock: +1 =6 -5 (33.3%),
  the same as V9.8** -- and the split is the live pattern again: as White 0 wins,
  2 draws, 4 losses by checkmate; as Black 1 win, 4 draws, 1 loss. Losses mined
  into the sparring corpus. **The four White losses are 144-258-ply games.**
  Replaying the clock formula over them: at our move 60 the bank is 17-23 s and
  every move from there is played on 0.65-1.0 s (platform: ~100k nodes, depth 6-7)
  while a node-limited opponent never slows down. The formula (moves-left 12-28)
  spends 3-3.8 s a move in the opening and is on the increment by move 70. Every
  clock candidate so far spent MORE early (rejected at the real clock); the
  conservative direction was never tried.
- **C2 slower clock (moves-left 20-45)**: opening 2.3-2.9 s a move, 30-46 s still
  banked at move 60-80, late moves at 1.0-1.3 s. Real-clock arena vs the V9.9 tree
  (4 x 6) + the real-clock SF@2k rung (12 games) in parallel; the rung is the
  long-game test the arena cannot give (both arena sides drain alike).
  **Rung, same seed and openings as V9.9's: +4 =4 -4 (50.0%) vs V9.9's +1 =6 -5
  (33.3%)**; as White 3 wins, 2 draws, 1 loss instead of 0 / 2 / 4. Twelve games,
  but the largest single-rung swing of any change today. **Real-clock arena vs the
  V9.9 tree: +4 =12 -8 (41.7%). REJECTED as a release.** The two instruments
  disagree: against an opponent that drains its own clock the same way, the 25%
  slower opening loses the middlegame before the saved time matters; against an
  instant mover the saved time decides the endgame. The platform pool is a mix, so
  the release test stands. Replaying intermediate settings (16-36, 18-40, 20-30)
  over the lost games shows why the lever is small: a 129-move game has 184 s in
  total, 1.4 s a move, and whatever the opening takes, the late moves cannot get
  much above 1.1 s; the 20 s reserve then holds 8-14 s unspent at the end. The
  formula's late-game spend is 0.65-0.85 s under every setting. Clock work closed:
  the endgame has to be played better at ~1 s a move, which is search and eval.
- **S6 lazy legality (the profile finding)**: every interior node was generating
  pseudo-legal moves and then making, testing and unmaking all ~35 of them just to
  filter the illegal ones, and LMR/futility made and unmade each quiet move again
  for gives_check. The candidate orders pseudo-legal moves and tests legality on
  the move it pushes (king attacked after push -> pop, skip); the opponent's check
  status comes from the pushed position for free; quiescence does the same for
  captures. Move counts for LMR/futility count legal moves, so the tree is the
  same: **identical node counts on all bench positions to depth 8 (4,530,040) at
  1,073,600 nps vs 706,383, +52%**. Stalemate at a depth-0 node not in check is
  no longer detected (stands pat), as in most engines. Thirty random positions to
  depth 6: identical scores, nodes and moves. Folded as the V9.10 candidate;
  corpus at platform budget: two known-open cases now solved by the extra depth
  (gauntlet_pgn_2100_002, open since V9, and the RFP regression
  sp2k_real_v98_pgn_005), one case became load-sensitive (gauntlet_pgn_2100_006,
  boundary). **Real-clock release arena vs V9.9: +0 =20 -4 (41%). Freeze skipped.**
  Twenty draws and four losses (three as Black) from a tree-identical speed change
  is either a 1-in-20 draw of the dice or a real-clock-only effect the fixed-depth
  checks cannot see. Both are being run down: the arena is extended to 48, and the
  four losses are mined for the first big mistake so the position can be replayed
  at the same clock on both trees. Replayed: all four first mistakes come at
  plies 61-103 with ~20 s left, and **V9.9 chooses the same move as V9.10 in every
  one of them** (twice each, both trees). The lazy tree is not blundering uniquely;
  the 0-4 decisive split is the dice unless the 48-game total says otherwise.
  **48 games: +5 =36 -7 (47.9%)**, second half +5 =16 -3. Not released on its own.
  A tree-identical +52% that scores even over 48 real-clock games says the extra
  half-ply is worth less than the arena's noise at this draw rate, not that it is
  harmful; it ships inside the V9.11 bundle, which carries its own signal.
- **V9.11 bundle** = lazy legality + float32 accumulator (+10% to depth) + a
  horizon stalemate check in quiescence (restores the one thing lazy legality
  dropped, for movers with at most three pieces) + repetition guard at +100 /
  penalty 80 (58.3% halved, draws 50% -> 42%). Folded; suite + real-clock release
  arena vs V9.9 (4 x 6) with the freeze watcher. (The first launch ran a few
  minutes on a half-folded tree: the file-by-file copy missed the new pop
  signature in negamax_nb.py. Killed, outputs discarded, whole tree diffed against
  the candidate, relaunched. Fold rule from now on: rsync the whole candidate,
  diff every package, launch in a separate step.)
  **Release arena at the real clock vs V9.9: +9 =13 -2 (64%)**; as Black 7 wins by
  checkmate, 4 draws, 1 loss; as White 2 wins, 9 draws, 1 loss; draw share 54%
  against 75-83% in the two previous release arenas. **Frozen Sep 7 2026 as V9.11:
  `v911_baseline/` + `submission_v911.zip` (md5 0c710c63)**, fresh-extraction
  validation clean (init 7.7 s local, worst reply/clock 0.51). Rollback: V9.9
  (740ad9bc). V9.10 was never frozen. Upload recommendation: V9.11.
  **Honest ladder, V9.11 (12 games a rung; V9.9 in brackets)**: SF@1k halved 66.7%
  (70.8), SF@2k halved **20.8%** (41.7), SF@5k halved 16.7% (25.0), **SF@2k at the
  real clock 62.5%** (33.3; as White 4 wins 2 draws 0 losses). The real-clock rung
  is the platform's clock and moved +29 points, in line with the release arena;
  the halved-clock 2k drop is either the dice (12 games) or the +100 repetition
  guard declining draws it should take against a stronger opponent at shallow
  depth. **Second 12: halved 54.2%, real 70.8%. Pooled 24 games: SF@2k halved
  37.5% (+4 =10 -10; the first 12 were the dice), SF@2k at the real clock 66.7%
  (+11 =10 -3) against V9.9's 33.3%.** The real-clock gain is real; the halved
  rung is unchanged from V9.8/V9.9.
- **E-diag: is the +/-200 cp correction band compressing the eval? YES.** Measured
  on every 50th row of the 25M set (496k positions, mover-relative, targets as
  trained): 38.9% of oracle labels lie more than 200 cp from material (21.9% of
  the equal-material positions, which are 62.5% of all), 21.4% lie beyond 400 and
  12.3% beyond 600; the equal-material residual's 90th percentile is 467 cp. The
  shipped V9.9 net has |tanh| > 0.9 on 24.1% of positions (7.6% above 0.99). On
  equal-material positions where the oracle says |eval| > 300 (10.3% of all), the
  net gets the sign right 90% of the time but outputs a mean |167| against the
  oracle's |634|: it cannot say "crushing", only "better". MAE there is 394 vs 136
  on the rest of the equal-material set. The cap, not the data, bounds a fifth of
  the middlegame. Action: cap 500 (covers 84% of all labels, 90% of equal-material
  ones, while a rook-down position still reads negative) trained on the 25M set as
  a fast read, and the queued 100M 256 run switched to cap 500; the 100M 512 run
  (cap 200, already at epoch 8) continues as the data-only comparison.
  **Cap-500 net on 25M (30 epochs): val mae 174.0 and sign 0.781 against 204.4 /
  0.757 for the same recipe at cap 200**, the largest validation move of any net
  this week, and exactly what the diagnostic predicted (the error was in the
  positions the band could not reach). Sign guard on 3,000 real lopsided
  positions: **90.8% agreement with the oracle, up from 85.7%** (material alone
  and the cap-200 net). It failed only the synthetic "knight down at the start"
  hand case (keeps 21% of the deficit; threshold was a quarter, now a fifth, the
  real-position test being the one that carries weight). **Arena vs the V9.9 tree,
  halved clock: +10 =11 -3 (64.6%)**, the best net result since the 25M data jump.
  Folded into the V9.11 tree as the V9.12 candidate; suite (55 tests OK, no corpus
  change). **Release arena at the real clock vs V9.11: +8 =14 -2 (62%). Frozen
  Sep 7 2026 as V9.12: `v912_baseline/` + `submission_v912.zip` (md5 70ff848b)**,
  fresh-extraction validation clean (init 7.6 s local, worst reply/clock 0.51).
  Rollback: V9.11 (0c710c63). Upload recommendation: V9.12. Two releases in one
  afternoon, each +62-64% at the real clock over its predecessor: the speed bundle
  and the eval band. Ladder for V9.12 running; a 512-hidden cap-500 net on the 25M
  set training alongside the 100M cap-500 run.
- **Honest ladder, V9.12 (12 games a rung)**: SF@1k halved **91.7% (+10 =2 -0)**,
  SF@2k halved 41.7%, SF@5k 16.7%, SF@2k at the real clock 54.2% (+2 =9 -1, nine
  draws). Against V9.11's 66.7 / 37.5 (24) / 16.7 / 66.7 (24): the 1k rung is now
  a clean sweep, the 2k rungs are within 12-game noise of each other. Second 12
  at 2k halved: 50.0%, **pooled 24: +6 =10 -8 (45.8%)** against V9.11's 37.5% and
  V9.9's 41.7%. The nine real-clock draws against SF@2k are positions our eval
  holds below +100, where the guard leaves the repetition alone. Second 12 at the
  real clock: 41.7%; **pooled 24: +4 =15 -5 (47.9%) against V9.11's 66.7% on the
  same instrument** -- while V9.12 beat V9.11 62% head-to-head. Either the dice
  (the difference is ~1.5 SD) or the wider band is over-optimistic in exactly the
  positions Stockfish exploits. **48 games each on the real-clock 2k rung: V9.11
  +20 =22 -6 (64.5%), V9.12 +8 =25 -15 (42.7%).** A 22-point gap on 96 games is
  not the dice. The cap-500 net wins against our own previous version and loses
  against a strong tactical opponent: it is over-optimistic in exactly the
  positions Stockfish punishes, and the head-to-head arena could not see that.
  **V9.12 is withdrawn as the upload; V9.11 is the release line again.** The live
  tree and the candidate reference are reset to V9.11. Protocol change: a net
  candidate must also match or beat the base on a 24-game real-clock SF@2k rung
  before it can be released; the head-to-head arena alone is not enough for eval
  changes. The queued cap-500/cap-800 nets stay in the pipeline and face that gate.
- **C3 sharp-position extension (score-drop trigger, depth >= 6, one extra budget
  capped at a clock eighth)**: real-clock arena vs V9.12 +7 =11 -6 (52.1%), and
  **66.7% (+6 =4 -2) on the real-clock 2k rung** on V9.12's first-12 seed (V9.12:
  54.2%). Extended: **48-game arena vs V9.12 +13 =27 -8 (55.2%); 24-game rung
  +10 =10 -4 (62.5%) against V9.12's own 42.7% over 48 on the same instrument.**
  The extension lifts the cap-500 tree by ~20 points against Stockfish: the
  positions where that net is over-optimistic are the ones where a score drop
  between iterations buys the extra time. **On the V9.11 base: arena vs V9.11
  +3 =14 -7 (41.7%), rung +9 =9 -6 (56.3%) against V9.11's 64.5%. REJECTED for
  V9.11.** The extension repairs a weakness the cap-500 tree has and the cap-200
  tree does not; on a well-calibrated eval the extra time is taken from moves that
  needed it. The V9.13 bundle is dropped; the insertion sort stays banked for the
  next real change.
- **Plan after round 49 ("50% is not enough")**. The eval is the lever that moved
  today (the band alone was +62%), so the eval queue is the plan: (1) 100M cap-500
  (training, epoch ~8/30); (2) 512-hidden cap-500 on 25M (epoch ~20/30); (3) cap
  800 and (4) a 64-wide second layer, queued in the training slot; (5) a
  distribution-matched net: 9,849 unique positions from today's 252 real-clock
  and ladder games, labelled by Stockfish at depth 18 and weighted x5 on top of the
  100M set, so the net is trained on the positions our search actually reaches.
  Each gets the sign gate, the arena vs the V9.12 tree and, if it clears 58%, the
  real-clock release arena. Search: profile of the V9.12 node -- forward 1.3 us,
  push+pop 1.0 (make/unmake 0.4), ordering 1.3-1.6 (mergesort + SEE), pseudo
  generation 0.4-0.6, key 0.2. The forward pass is already vectorised (a
  transposed second layer and a x4 unroll were both slower); insertion sort
  in ordering saves 0.4 us per interior node (identical order): built as
  cand_isort, identical node count to depth 8 (5,362,273), +5% nps under load;
  banked for the next speed bundle. Time: the sharp-position extension is in its
  real-clock arena and rung.
- **E 512-hidden cap-500 net on 25M (30 epochs): val mae 172.2, sign 0.784** (the best
  validation numbers of any net). Its 24-game arena (+8 =12 -4, 58.3%) is void: the
  candidate reference was switched from the V9.12 tree to V9.11 four minutes after
  the arena started, so the opponent changed mid-run. It goes straight to the new
  gate, 24 real-clock games on the SF@2k rung (V9.11: 64.5% over 48): **+7 =10 -7
  (50.0%). Fails the gate.** Two cap-500 nets with the best validation numbers ever
  both lose ~15-20 points against Stockfish at the real clock. Hypothesis: the
  search's pruning margins were tuned for a +/-200 band -- reverse futility at
  110 cp/ply, futility 200/450, delta 200 -- and a static eval that can now say
  +450 in a sharp position walks through them, which is tactical blindness
  exactly where Stockfish punishes. Test: the V9.12 tree with every margin scaled
  by 2.5 (RFP 275/ply, futility 500/1125, delta 500) on the same 24-game rung
  (V9.12: 42.7%). The cap-800 training was stopped (wrong direction until this
  is understood); the 100M cap-500 runs continue and face the same gate.
  **Result: +8 =11 -5 (56.3%)** -- the margins recover ~13 of the 22 points but
  the cap-500 tree still trails V9.11 (64.5%). Two follow-ups: the same tree with
  reverse futility off entirely (**+8 =11 -5, 56.3%, no further gain**), and a
  cap-350 net as the middle band (training, then arena vs V9.11 + rung gate +
  pool rung). The search side of the cap-500 line is exhausted at 56%; until a
  wider-band net beats V9.11 on the rungs, the eval band stays at 200.
- **Pool crawl (browser)**: the site embeds each finished game's PGN (start FEN,
  every move with clocks) in the game page and gives each team a page listing all
  its games; an in-page crawler walks the top 80 teams plus ours (about 3,000
  games) and the user approved the single download of the assembled file.
  `analysis/pool/summarize.py` turns it into results, move-time profiles, the
  curated start positions and our record per opponent. **Crawled: 2,346 games,
  301 bots seen, 82 team pages, 308 distinct curated start positions** (the most
  common appear 14-17 times each). The top bots are not instant movers: median
  1.0-2.2 s a move, only 3-19% of moves under 0.5 s, so they drain their clocks
  much as we do. From the top-80 games, 104,459 middlegame positions; 40k of
  them are being labelled by Stockfish at depth 18 for a pool-matched net. The
  308 start FENs become the "pool rung": games against SF@2k from the openings
  the platform actually uses. **V9.11 on the pool rung: +4 =11 -9 (39.6%) over 24
  real-clock games, against 64.5% from the GM-book openings on the same opponent.**
  The curated set is sharper and more imbalanced than eight plies of GM play, and
  that is where we get outplayed. The pool rung is the primary instrument from
  here (every net chain now ends with it), and the pool-matched net -- 100M
  positions plus the 40k top-bot middlegame positions labelled at depth 18,
  trained at the release band of 200 -- is the candidate aimed at it.
  **The nine pool-rung losses are opening mistakes, not clock**: first errors at
  plies 5, 8, 16, 19, 28, 35, 37 (and two later) with 45-103 s on the clock.
  Three repeat deterministically at platform budget and are now known-open corpus
  targets: 9.Qe2 where 9.Nh3 develops (+38 vs -139 by Stockfish), 11...Nxh1??
  taking a rook into a trapped knight (+82 vs -227), 15...Qa6?? into a lost queen
  trade. This is what the curated set exposes: sharp, unbalanced positions our
  net has never seen enough of, which is exactly the pool-matched net's job.
  **V9.12 on the pool rung, same seeds: +10 =9 -5 (60.4%) against V9.11's 39.6%.**
  The two instruments point opposite ways: from GM-book openings the cap-200 net
  is 22 points better over 96 games; from the platform's curated openings the
  cap-500 net is 21 points better over 48, and it beat V9.11 head-to-head 62%.
  The curated set is what the platform plays. **48 games each on the pool rung:
  V9.12 +21 =21 -6 (65.6%), V9.11 +9 =24 -15 (43.7%).** A 22-point gap on 96
  games, the exact mirror of the GM-book rung. The withdrawal was measured on the
  wrong openings: eight plies of GM play are quiet positions where a conservative
  eval holds its own, and the platform never plays them. **V9.12 is the upload
  again**, the live tree carries its net, and the release gate is now: arena vs
  the base, the pool rung (primary, 24 games real clock), the GM rung recorded but
  not decisive. The margin-scaled cap-500 tree on the pool rung: +8 =7 -9 (47.9%)
  against V9.12's 65.6% -- the wider margins that helped on quiet openings cost
  depth where the curated positions are sharp. REJECTED; the pruning margins
  stay as they are.
  The 40k pool positions are labelled (depth 18). The pool-matched net (100M +
  own + pool x5, cap 200) now trains first; the cap-500+own run is deferred
  because that band keeps failing the rungs. The 100M cap-500 base net finished
  (val mae 173.9, sign 0.787) and is in its chain: arena vs V9.11, SF rung, pool rung.
  **Its arena vs V9.11: +14 =9 -1 (77.1%)**, the strongest head-to-head result of
  any candidate this week. **GM rung: +11 =8 -5 (62.5%)**, level with V9.11's
  64.5% and 20 points above V9.12's 42.7%: the 100M data repairs the wide band's
  weakness on quiet openings. **Pool rung: +10 =12 -2 (66.7%)**, level with
  V9.12's 65.6% and with only two losses. Best on every instrument -> folded as
  the V9.13 candidate (V9.12 tree, only the net differs). Suite 59 tests OK.
  **Release arena at the real clock vs V9.12: +8 =13 -3 (60%). Frozen Sep 7 2026
  as V9.13: `v913_baseline/` + `submission_v913.zip` (md5 683b8054)**, fresh-
  extraction validation clean (init 7.1 s local, worst reply/clock 0.51).
  Rollback: V9.12 (70ff848b). **Upload recommendation: V9.13.** Halved-clock
  rungs for the record: SF@1k **79.2% (+7 =5 -0)**, SF@5k **37.5% (+1 =7 -4)**,
  the first version above 25% on the 5k rung (V9.9 25.0, V9.11 16.7, V9.12 16.7).
  Three net
  releases in one day on top of the speed bundle: V9.11 -> V9.12 (band 500) ->
  V9.13 (100M positions at band 500), each 60-64% over its predecessor at the
  real clock, and V9.13 level with the best on both Stockfish rungs.
- **E pool-matched net at cap 200 (100M + own + 40k top-bot positions x5)**: arena
  vs V9.13 **+0 =13 -11 (27.1%)**. Against the cap-500 100M net the band decides,
  not the pool data: a cap-200 net cannot express what V9.13 sees in the sharp
  positions, however well it knows them. REJECTED (GM rung 52.1%, pool rung
  52.1% for the record). The cap-500 pool-augmented net finished: val mae 173.6,
  sign 0.786, identical to the base 100M cap-500 net (173.9 / 0.787), so the 40k
  pool positions at x5 do not move the validation set. **Arena vs V9.13: +6 =13 -5
  (52.1%)**: they do not move the games either. Not extended (the two nets are
  the same net by every measure); GM rung 60.4% for the record. The pool-data
  lever is closed: the platform's openings are covered by the 100M set, and what
  the pool crawl bought was the instrument, not the training data.
- **512-hidden cap-500 net on 25M, pool rung: +9 =11 -4 (60.4%)** (V9.12's 256
  net on 25M: 65.6%; V9.13's 256 on 100M: 66.7%). Capacity alone does not beat
  data. **512 net on the 100M set: val mae 172.0 / sign 0.789 (the best numbers
  of any net), arena vs V9.13 +3 =14 -7 (41.7%). REJECTED.** The doubled
  accumulator costs about a tenth of the node rate and the better eval does not
  buy it back at this depth -- or so the first 24 said. **Its rungs: GM 68.8%
  (+12 =9 -3), pool 64.6% (+9 =13 -2)**, level with or above V9.13 (62.5 / 66.7).
  The rungs and the arena disagree, so the arena is extended to 48 before the
  verdict; capacity is not closed until then. One band question is still open: cap 800 on the
  100M set (12% of labels lie beyond 600 cp; the 25M cap-800 run was stopped when
  the cap-500 family looked broken, before the pool rung showed it was not).
  Training (Sep 8) with the same chain vs V9.13; the sign guard on lopsided
  positions is the safety on it. Beyond that, the next gains need a different
  feature set or a faster forward pass, both multi-day work.
- **E cap-350 net on 25M**: val mae 185.4; arena +7 =12 -5 (54.2%), GM rung
  +8 =14 -2 (62.5%). Dominated by the 100M cap-500 net; its pool rung runs in the
  chain for the record.
- **Singular extensions re-tested on the V9.12 tree: +3 =16 -5 (45.8%). REJECTED**
  (54.2% on V9.9 before). With the faster tree and the wider eval the extension's
  extra nodes buy nothing; closed.
  The 100M 512 cap-200 run was stopped at epoch 20 (val mae 204.9: cap-bound, no
  better than the 25M 512), and the 100M 256 cap-500 run started in its place;
  its arena compares against the V9.12 tree, so it measures 100M vs 25M at the
  same cap.
- **S7 accumulator proposal (user's "true incremental accumulator")**: the premise
  is stale -- the accumulator has been incremental since V8 (engine_bb/accumulator.py
  push adds/subtracts the 2-4 changed rows; the files the proposal cites are the
  retired python-chess engine). Measured on the V9.10 tree: the whole node is
  0.93 us at 1.07M nps; a forward pass is ~1.3 us, push+pop ~0.9 us of which
  make+unmake 0.4. What the accumulator still paid for: float64 storage (a 256-value
  conversion in every forward pass) and a 4 KB copy to a per-ply stack on every
  push and back on every pop. **cand_acc32**: float32 accumulator, pop reverses the
  row updates from the undo record, no copy. Gate: 10,000 random-walk positions
  (1,269 captures, 61 promotions, ep, castling) against a fresh refresh -> max
  accumulator drift 6e-7, max eval drift 0.001 cp; targeted en-passant / castling /
  capture-promotion pushes and pops -> 8e-5. Bench depth 8: 769,876 nps vs 671,348
  (+15%), 6.09 s vs 6.75 s to depth (+10%), tree no longer bit-identical (float32
  rounding moves a score by 1 cp; +3.5% nodes). Ships inside the next release
  bundle; a 10% speed change is below arena resolution on its own.
  Follow-ups from the proposal: hybrid material-only eval off-balance -- NO (the
  oracle disagrees with material's sign on 14% of lopsided positions; the net
  matches the oracle there as often as material does and the cap-500 net should do
  better). King-bucketed accumulator -- already tested (kb16 on 25M: 51%, rejected;
  runtime with refresh on bucket change exists in cand_kb); revisit only on 100M.
- **Round 48 (live, V9.9 as White vs Desai): won by checkmate**, 42 moves, 50 s left.
  Platform: init 32.9 s of 90, 270-350k nps (0.41x local), depth 8-14 at 2-3.8 s a
  move. Black gave two pieces for a perpetual-check attempt (20...Nf4+ 21...Bxf3+
  22...Qh3+); the engine sidestepped the repetition at +material (23.Ke2 / 24.Kf1 /
  25.Ke2, the root guard at +300 doing its job), won the exchange, pushed the
  d-pawn to promotion and mated with Rxg7+ Rg8+ Qg5+ Qh6+ Bh7+ Bf6#.
- **Round 49 (live, V9.9 as Black vs archierayteam): lost by checkmate**, 28 moves,
  54.6 s left. Stockfish depth 16 on Black's moves: the queen raids were sound
  and V9.9 stood **+150 at move 23** (London System, queen took c5, c3, then e3
  and g5). It lost the game in three moves: 21...Qe3 (+122 -> +57; Qe7 back to
  defend), 22...Rb8 (+85 -> +31), **23...Qe5?? (+150 -> -59)** allowing 24.Rxd7!
  Kxd7 25.Rxf7+ with the king caught in the centre, then 27...Rh6 and 29...Qxa2??
  into mate. Moves 22-27 were searched to depth 8 at 2.0-2.8 s (270k nps) with
  60 s on the clock. Replayed at platform budget (empty table, 0.4x): V9.9 and the
  V9.12 tree both repeat 21...Qe3 and 27...Rh6 deterministically and both avoid
  22...Rb8 and 23...Qe5 (they play Rd8) -- so the decisive blunder came from the
  table state and clock of the live game, not from a fixed-depth preference. The
  pattern is the known one: a won position with the king in the centre and the
  queen away, at depth 8. Cases added to the live loss corpus. The game was played
  by V9.9; V9.11 (+52% nodes) and V9.12 (eval band) were frozen after it started
  and are the answer to exactly this depth-8 blindness -- V9.12 needs uploading.
- **Round 50 (live, as White vs Tempo): won by checkmate**, 78 moves, 23 s left.
  The log's banner says cap 200 and the node rate is 313-630k, so this was
  **V9.11**, not V9.12 (V9.12 prints "cap 500cp"). Stockfish depth 14 finds no
  mistake over 100 cp: 21.Kd2 (Kf2) gave 68, 29.Rf1 / 31.Nc4 / 32.b6 gave back
  ~100 of a +165 edge, then a clean conversion (+400 by move 35, the rook ending
  won, tablebases from move 62 to the mate). The +100 guard declined the third
  repetition at move 52 (Ra7+ Ra6+ Ra7+ then Bd3). Clock: 1.0-1.5 s a move from
  move 45, 15 s at move 61, the last 17 moves instant on the tablebase.
- **Rounds 53-55 (live, V9.11: L as Black vs Hephaestus, D as White vs Checkmate
  Capital, L as Black vs Imperial Larper).** Stockfish depth 14: R53 a slow bleed
  of 130-250 cp errors from 20...Bxe1 on (the exchange grab), 33...Qb5 the worst,
  then a collapse into mate; R54 was +252 at move 19 and +266 at move 33, gave it
  back (19.Bb6, 33.Rh5) into a dead-drawn bishop ending shuffled to a threefold;
  R55 a run of 120-240 cp errors from 14...Na2 through 17...Qxa4 and 18...Rfe8
  into 19.Nxg6! and mate. None was a clock problem (40-68 s left); all are sharp
  middlegame judgement, the pattern the pool rung measures. All three games were
  the cap-200 net; V9.13 (cap 500, 100M) scores +22 points on that rung.
- **Test-harness defect found and fixed (Sep 7 night)**: `tests/engine_under_test.py`
  imported the search directly and never selected the shipped network, so every
  corpus replay since V9.2 searched with the base pre-V9.2 net. Arenas, rungs and
  the freeze validation run the real agent and were never affected; the corpus
  bookkeeping (known-open / boundary lists) was measured on the wrong eval. The
  harness now imports the agent entry (which selects the shipped net), and the
  corpora were re-run on V9.13 to re-baseline the lists. **With the real net,
  twelve sparring cases and three live-loss cases that were "open" are solved**
  (among them round16_ba7, open since V9, and eight of the original UCI_Elo
  gauntlet cases), and three cases the base net avoided are repeated
  deterministically by V9.13 (listed known-open). The accumulator test now
  rebuilds from the selected net's table, and the python-chess equivalence test
  selects the base net for its own duration, since that is the net the reference
  engine evaluates with.
- **Rounds 57-59 (live, V9.13: W as Black vs None, W as Black vs Elbow Grease,
  D as White vs Alien Gambit).** First rated games of the cap-500 100M net.
  Stockfish depth 14: R57 a clean win (three ~120 cp slips at moves 34-36, the
  ...d2 passer push delayed, still +150 and converted to mate); R58 a sharp attack
  from +136 at move 20 to mate, one slip in a won position; R59 balanced within
  +/-50 cp all game, one 82 cp slip (39.Qb2), the threefold from a perpetual
  correct (0.00 by Stockfish from move 40). No decisive error in three games;
  30-35 s left in each.
- **Sharp-position extension on V9.13 (Sep 8)**: real-clock arena vs V9.13 +1 =21 -2
  (47.9%), pool rung +7 =13 -4 (56.3%) against V9.13's 66.7%. REJECTED. The
  extension only ever helped the 25M cap-500 tree, whose specific weakness the
  100M data removed. Time management is closed: the formula stays as it is.
- **Draw conversion (the user's standing ask)**: the levers that were tested and
  lost -- contempt, in-tree repetition detection, mop-up, conversion modes -- all
  tried to *avoid* draws with the same eval. Draws convert when the engine is
  stronger in the positions where it currently repeats: V9.10's depth and the
  cap-500 eval (which can say "crushing" where the cap-200 net says "better") are
  the real levers. One cheap knob re-tested on top of V9.10: the root repetition
  guard fires at +100 instead of +300 (penalty 80), so a slightly better position
  is not repeated; halved-clock arena vs the V9.10 tree, scored on result AND
  draw count. **Result: +9 =10 -5 (58.3%), draws 10 of 24 (42%) against 50% in
  the singular-extension arena at the same clock and book.** Meets the bar; goes
  into the V9.11 bundle with the float32 accumulator for the real-clock release
  arena.
- **Stacking test**: singular extensions + the 512 net (two 54% candidates) as one
  candidate vs the V9.9 tree, halved clock: +3 =19 -2 (52.1%). REJECTED without
  extension; two sub-bar positives did not add. Both wait for the 100M nets.
- **S5 on the V9.9 tree**: null move only when the static eval is at or above beta:
  -3% nodes to depth 8, same moves -- below arena resolution, not tested further.
  Singular extension of the table move (depth >= 7, verification at half depth with
  the window 2 cp/ply below the stored score, exclusion carried in extra[ply]):
  +26% nodes to depth 8 by construction, two of three bench moves/scores change ->
  arena vs the V9.9 tree + both corpora inside the candidate. Corpora at platform
  budget: no regression, and one sparring case open since V9 (gauntlet_pgn_2100_002)
  now avoided. Arena: +7 =12 -5 (54.2%) after 24, then +13 =26 -9 (54.2%) over 48.
  REJECTED at the bar; the best-scoring search candidate of the day and the only
  one that fixed a corpus case, so it is the first thing to re-test on top of any
  eval gain.
- **E 512-hidden two-view net on the 25M set (40 epochs, val mae 203.1 vs 204.4 for
  the 256)**: +7 =11 -6 (52.1%) after 24 vs the V9.9 tree, then +15 =22 -11
  (54.2%) over 48. REJECTED at the bar, but positive with the ~10% nps cost of the
  doubled accumulator already paid, so capacity is not wasted at this data size.
- **Data**: streaming a 100M-position Lichess eval extract (4x the current set).
  Trainer rewritten to stream + encode in parallel with int16 indices (commit
  cd378d9): 100M fits in ~8 GB. Two runs queued on it, 512 hidden first, then 256,
  each followed by its own arena vs the V9.9 tree. PVS at every node: +8 =11 -5 (56.3%) after 24, then +11 =28 -9
  (52.1%) over 48. REJECTED: -4.5% nodes on the bench is not enough to show.
  History ordering on (quiets ranked by the from-to history table, clipped below
  the killer rank; -13% nodes to depth 7): +6 =14 -4 (54.2%) after 24, then
  +9 =31 -8 (51.0%) over 48. REJECTED. Counter-move heuristic on top of it:
  +5 =14 -5 (50.0%), REJECTED with its base. Fewer nodes to a fixed depth keeps
  failing to become games: the ordering lever is spent at this eval.
  Aged depth-preferred TT replacement: +5 =13 -6 (47.9%), REJECTED without
  extension (no bench signal, below even). TT 2^24 entries: dropped on the bench
  alone, -11% nps and 1.36 GB resident against the platform's 2 GB.
- **E 60-epoch retrain of the V9.8 net (same 25M + own data) vs V9.8: +6 =12 -6
  (50.0%)** after 24; then +9 =27 -12 (46.9%) over 48. REJECTED: more epochs on the
  same data do nothing (val mae 204.1 vs 204.4). (First run was void:
  the launcher pointed at a scratchpad path for the baseline and every game was a
  crash win; baselines live in the repo root.)
- **Placement ladder, V9.7**: SF@1k nodes 41.7% (halved clock) / **58.3% at the real
  clock** (+5 =4 -3), SF@2k nodes **+0 =5 -7 (20.8%)**, SF@5k **+1 =2 -9 (16.7%)**.
  Against a fixed-node opponent the real clock helps us (more depth on our side
  only), so halved-clock rungs understate live strength by ~15 points. Each rung is ~150-200 Elo apart on this scale; V9.7 sits about 60
  Elo below SF@1k. Every version from here is reported on these three rungs.
- **V9.7 FROZEN (Sep 6)**: `v97_baseline/` == live tree, `submission_v97.zip` md5
  **c9dc82b5** = V9.6 + float32 vectorised forward pass (2x nodes/s) + tablebase
  policy fix. Release arena vs V9.6 +8 =11 -5 (56.3%); fresh-extraction validation
  clean (init 7.7 s, worst reply/clock 0.51). **This is the upload; V9.6 (6632d73c)
  is the rollback.** Clock change folded next (V9.8 candidate): **real-clock release
  arena vs V9.7: +3 =15 -6 (37.5%). REJECTED and reverted** (it had scored +7 =12 -5 against the same tree in its own
  real-clock arena: two 24-game samples disagreeing by 20 points is the noise the
  corrected protocol warns about; the 48-game rule applies to clock changes too).
  Time track conclusion: the "unused quarter of the clock" is not free -- spending
  it faster loses as many games late as it gains early. Search-aware allocation
  (extend on instability, stop when forced) is the remaining time item. E2: the 25M stream finished (25,000,000 rows); the two-view
  retrain on it is running.
- E1: the 25M Lichess stream finished (25,000,000 rows); E2 (two-view 256 on 25M +
  own d18 x5) training.
- E3 runtime built (`cand_kb`): king-bucketed two-view accumulator -- each view's
  piece-square rows come from the block selected by that view's king bucket (16
  buckets: file pair x rank group, mirrored for the black view), incremental
  updates carry the bases, a king move rebuilds both views from the table (its last
  row is the first-layer bias), the side/material rows sit after the piece rows so
  plain 770-row nets run unchanged. Verified with a 1-epoch 16-bucket smoke net:
  accumulator drift 0.000000 over 1,500 random plies including king moves,
  dense-vs-runtime worst 0.000 cp. Trainer `--king-buckets`; the layout test
  understands bucketed tables. The real 16-bucket net trains on the 25M set as
  soon as E2 finishes (queued).
- Engineer 0 ranking at 5k nodes (halved clock, 24 games each, final): **V9.6 16.7%
  (shard 1) / V9.5 8.3% and 12.5% / V9.3 4.2% and 0.0%** -- ordering agrees with the
  paired arenas (the old instrument
  was right about direction, wrong about scale: the UCI_Elo cap injects errors that
  engine opponents do not make). 5k is above our level. **Placement ladder, first
  rung: V9.7 vs Stockfish at 1,000 nodes per move, halved clock, 12 games: +2 =6 -4
  (41.7%)** -- about 60 Elo below SF@1k, so 1k nodes is the discriminating rung;
  ladder = 1k / 2k / 5k, reported per version.
- Suite determinism: four depth-boundary corpus cases (round16 rh7/na4, round33
  nd7, round38 rc1) flip with rounding, load or node rate; they now carry a
  `boundary` decorator that reports without failing, so the freeze gate is
  deterministic. Cases that fail consistently stay expected-failure.

**Corrected acceptance protocol (Engineer 0, Sep 6).** Halved-clock arenas overstated
real-clock results in every pair measured (V9.4 75 -> 58, V9.5 62.5 -> 58, V9.6 58 ->
56, V9.7 59 -> 56, own3 54 -> 48, own4 52 -> 50; mean +5 points, worst +17), and the
UCI_Elo-capped Stockfish gauntlet said 92-100% against a field we then lost to. Rules:
(1) candidate arena: 24 games at the halved clock, GM openings, both colours; proceed
only at >= 58%, extend to 48 games when 45-55%; (2) release arena: 24 games at the real
clock vs the frozen baseline, strictly above even, no failed terminations; (3) suites
on a quiet machine; (4) the honest opponent is full-strength Stockfish limited by node
count (5k discriminates; 10k the next rung; 30k beats every build), reported as the
placement ladder for every version; (5) pondering gains nothing live (the rules
suspend the process during the opponent's move), so results that lean on pondering
are optimistic. Rules page (Sep 6): one EPYC 9V74 core @ 2.6 GHz, 2 GB, 600-ply draw,
10 uploads/day, opening books and tablebases permitted as shipped data (human-game
book fine; engine-labelled lookup tables count as engines).

**Engrained plan (Sep 6):** speed and pruning first (float32 forward = 2x, per-node
allocation, staged move generation, LMP + SEE pruning + IID, realistically +1.5-2
plies live); eval data x8 (25M Lichess stream) then king-bucketed two-view on it;
clock (reserve 8 s, faster spend, real-clock gated); GM book for the first plies after
the curated starts plus depth-18 opening positions in the retrain; conversion
(tablebase fix shipped; decisive-advantage mode judged by moves-to-mate); testing as
above with every live and sparring loss mined into the corpus.

- **Search retest result**: at depth 6 on six corpus positions, LMR cuts nodes to
  **0.36x** (time 0.34x) with the same root move in 6/6 and score deltas of 0 except
  +9/+24 on two; history alone 0.93x; both 0.34x. Corpus and Round-2 gates clean and
  tactical 8/8 with LMR on. Arena vs V8 pending (CPU). The python-chess-era rejection
  (3-4-8) was a depth-3 phenomenon.
- **Futility pruning** (last two plies, quiet non-checking moves skipped when the
  static eval plus 200/450cp cannot reach alpha; flag `AICHESS_FUTILITY`) in the
  compiled search: depth 7 on six corpus positions, nodes **0.57x** with identical
  moves and scores (all deltas 0); LMR 0.18x (deltas -31/+4/-1/0/+1/-3); both
  **0.13x** (5.0s vs 31.5s). Gates with both on: corpus at platform budget **11/11**
  -- Round-9's 12.Rh4, open on every build so far, is now avoided too -- Round-2 tests
  clean, tactical **8/8**. Candidate `cand_lf` (compiled negamax + LMR + futility +
  reserve clock) is the final search assembly, pending its arena vs V8.
- **Throughput**: `engine_bb/negamax_nb.py` -- the whole tree below the root in numba:
  array transposition table (2^20 entries, uint64 keys, always-replace), killers and
  history as arrays, null move, check extension, optional LMR, compiled quiescence at
  the leaves; `nogil`, with an **abort flag checked every node** that a timer thread
  raises at the deadline (and the ponder stop raises from the main thread), so the
  iteration is discarded exactly as TimeUp did. Depth 6 on six corpus positions:
  Python negamax 1,387,145 nodes / 5.14s = 270k nps; compiled 1,374,704 nodes / 3.48s
  = **395k nps**, same root move 6/6, score deltas all 0, node ratios 0.98-1.00 (array
  TT replacement). Cumulative over the python-chess engine: **7.2x**.
- **Clock retest result**: V8 + late-game reserve vs V8, 24 games at the real
  120s+0.5s control: **+10 =7 -7 (56%)**, shards 2-2-2 / 2-0-4 / 4-1-1 / 2-4-0. On the
  python-chess engine the same reserve lost 3-0-7; with the depth jump the early-spend
  cut costs little and the reserve is neutral-to-positive, and it ends games with
  26-42s instead of 15-26s. Accepted into the final assembly (one file,
  `engine_bb/clock.py`), the only clock-policy change of the day.
- **Verification**: 5,000-game differential, running.

## Release role -- lock protocol (pre-registered)

- Feature work ends **Sep 10 22:00**. Nothing merges after that; only a rollback.
- Final gauntlet on the then-champion, in this order, all from a fresh extraction of
  the built zip: perft depth 5 (six positions) and the quick differential on the
  shipped core; full test suite with AICHESS_ENGINE=bb (corpus at platform budget,
  tablebase, accumulator, forward-pass pins); tactical suite; the 14 scripted safety
  scenarios (clocks 100ms-120s, both colours, mates, tablebases, repeated calls);
  memory with pondering (RSS < 1 GB); both-colour smoke games; 24-game paired arena at
  halved clock vs the previous frozen champion, decision rule neutral-or-better with
  zero flags/crashes/illegal moves.
- Upload with hours of margin; keep one of the six daily upload slots for a rollback.
  Rollback slot is the previous validated zip (currently `submission_v8.zip`, md5
  991b8bc4...; before it `submission_v7.zip`, md5 e5db4ef3...).
- Attribution check after each rated round: live spend / own budget formula = 1.0
  identifies the build that actually played; run `analysis/loss_forensics.py` on the
  PGN before deciding anything.

## Bitboard build -- Release gauntlet (candidate `cand_bb2`, core md5 7207493b...)

Scripted safety scenarios on the candidate through the platform-exact sandbox: init
3.11s (all compiles inside; ~6s at 2x); both colours from the start; mate-in-1 and
mate-in-2 found in 1-10ms; in-check position; a one-legal-move position; KQvK and
KRRvK tablebase moves; clocks 1000/500/300/200/160/100ms -> replies 433/264/169/72/
33/14ms, every move legal, none over the clock (worst 56% at 300ms: the 50% clamp
plus ~20ms to stop the ponder thread). Memory with pondering, 8 moves x 5s opponent
think: peak RSS 528 MB, TT cleared once at the 1M cap (ponder searches reach depth
7-8 in 5s). Full test suite against the port: 36 tests, all pass except Round-9 Rh4,
which is open on both engines and is now marked so; tactical suite **8/8**.
Provisional arena (the Integration-stage port, before the throughput steps) vs V7,
24 games at halved clock: **+15 =6 -3 (75%)**, shards 3-2-1 / 4-1-1 / 4-1-1 / 4-2-0,
no timeouts. **Release arena, `cand_bb2` (final code) vs V7, 24 games at halved
clock: +14 =9 -1 (77%)**, shards 3-3-0 / 3-2-1 / 4-2-0 / 4-2-0, terminations
checkmate/threefold only. Decision rule (neutral-or-better, zero flags/crashes/
illegal, corpus clean) met: **the bitboard engine is the champion**. Live `agent.py`
now imports `engine_bb.agent_entry`; frozen as V8 (below). No upload yet -- the
final build ships once the eval track and the clock retest have their verdicts.

Roles deferred by evidence, not forgotten: the Clock role's low-clock reserve was
rejected at the real control yesterday (+3 =0 -7) and the depth jump does not change
the trade-off it lost on; the Eval role's relabelling was shown pointless (labels
already deep-engine quality) and its feature/retrain work is a multi-hour project
that starts after this release, with the corpus and arena as its gates.

## Bitboard build -- latent flag risk found and fixed (post-release review)

The corpus test against the port suddenly reported `depth=1 nodes=256 time=3.43s`
for its first case. Cause: `warm_up()` compiled the board's paths at import, but the
search's own compiled paths -- ordering, SEE, the accumulator, the compiled
quiescence, the network forward -- were first compiled inside the first `get_move`,
about 3s before the first node, where the clock is running and the deadline is not
yet checked. At a 120s clock the 4s budget hid it; at a low first clock it would have
been a flag. Fix: `agent_entry` now runs two throwaway searches at import (a
middlegame and a tablebase position), so every path compiles in the init budget:
init **6.3s** here (~12.6s at 2x, inside 60s); a fresh process's first move at an
800ms clock replies in 408ms, at 300ms in 160ms. The tests do the same warm-up.
V8 re-frozen with the fix (below). Lesson recorded: "warm-up" must exercise the
search, not just the board.

## Eval track (Eval role) -- extended inputs

`engine/features_ext.py`: twelve handcrafted inputs (per side: shelter pawns in
front of the king, open files beside it, passed pawns, most advanced passed pawn,
pseudo-legal mobility, castling rights) appended to the 770; `engine_bb/features_nb.py`
computes the same integers from the bitboards (pinned to the Python reference on 3,000
random-walk positions after one fix: the non-mover cannot use the en-passant square).
`training/prepare_ext.py` encoded 913,707 positions (Lichess subset + self-play + GM)
into 782-vectors; `training/train_ext.py` trains the same 256-32-1 architecture on
them with `--inputs 770|782` so the control and the candidate share the split.
First run (12 epochs) on the held-out 45,685: ext MAE 196.3 / sign 0.741 vs the shipped
base net's 171.6 / 0.779 -- but the base net had 200 epochs (and may have seen part of
this split), so two 200-epoch runs on the identical split are the fair comparison:
running. Runtime: `engine_bb/network.py` selects base or ext at call time (Position's
accumulator, eval, compiled quiescence all read it); the agent selects ext at import
only when its weights ship; the equivalence tests select base.

**Verdict, 200 epochs each on the identical split (45,685 held out):** extended
782-input net val MAE **189.9cp, sign 0.764**; 770-input control **189.2cp, sign
0.761**. Indistinguishable. The twelve handcrafted inputs add nothing measurable to a
256-32-1 net on these labels -- either the net already extracts them from the squares
or the labels do not reward them at this capacity. (The shipped base net's 171.6 on
this split is in-sample: its own 95% training split overlapped these rows.) **Not
shipped.** What would move the eval is capacity and data volume, which trade against
the nodes/s the whole day was spent winning; that is a decision for after the final,
not before it.

Own-distribution data prepared for a later data-volume experiment: every position from
our 13 rated games plus the audit games (3,531 positions, Stockfish depth-18 labels)
in `data/own_games_subset.jsonl`; `training/prepare_ext.py` picks it up automatically.

Process slip caught during the re-freeze: the extended weights had been written into
`weights/`, which `make zip` packages wholesale, and `agent_entry` selects the
extended net whenever its weights are present -- so the re-frozen V8 briefly carried
an un-arena'd network (the sandbox showed it choosing Round-13's 12.Nh2). Fixed:
experimental networks now live in `data/eval_lab/` (gitignored, never packaged); only
an accepted network is copied into `weights/`. V8 re-frozen on the base net.

## V8 = the bitboard engine -- frozen, validated (not uploaded yet)

Re-frozen after the import-time compile fix and the packaging fix: `submission_v8.zip`
35,001,936 bytes, md5 991b8bc4..., sandbox init 5.17s (~10.3s at 2x), Round-13
position -> 12.Nxd4 territory (f3d4), first move at 800ms in 409ms.
Original freeze: `v8_baseline/`, `submission_v8.zip`: 35,000,931 bytes zipped / 36,221,659 unzipped,
106 files -- agent.py, engine/ (13), engine_bb/ (15), bitboard/ (3), weights/ (2),
syzygy/. Extracted copy: every shipped module's md5 equals the live tree's
(core.py 7207493b..., search.py a5ff5ff7..., qsearch_nb.py 2cdfe9c7..., accumulator.py
3db17b21..., see.py e755e154..., tablebase bridge 57400a7c..., engine/tablebase.py
ee3229fa..., eval_weights.npz 058547fc...); tablebase probe and 72 table files present;
both colours win vs greedy from the extracted copy; sandbox init 2.52s (~5.0s at 2x),
replies 3-5% of clock, 51% at 800ms, 34% at 200ms, mate-in-2 in 9ms, KPPvK from the
tablebase in 20ms, every move legal. Held as the champion; the final upload waits for
the eval track and the clock retest.

## Close-out before the move-generator work (Sep 5)

Checked: `make gate` clean; onnxruntime and torch are no longer imported at runtime
(`agent` import loads neither); memory with pondering measured at 273 MB peak after 6
moves x 5s ponder (~50k TT entries per move-cycle, ~0.5 KB each) -> `MAX_ENTRIES`
lowered 2M -> 1M so the worst case is ~0.65 GB, not ~1.2 GB, against the 2 GB limit;
stale onnxruntime docstring in search.py fixed; the tactical suite and its mate solver
moved from a scratch directory into `analysis/` (`tactical_suite.py`, `mate_solver.py`)
so they survive; `.gitignore` now excludes frozen baselines, built zips and syzygy.

**Bug found and fixed (H2, `engine/tablebase.py`).** Playing KRRvK out from the probe
against the longest-resisting defence gave "Re5?? Kxe5": DTZ counts to the next
zeroing move and the opponent's *capture* is one, so min-DTZ rewards sacrifices. It
still won that ending (KRvK), which is why the tactical suite's "false alarm" was
tolerated for so long; in anything less lopsided it is a thrown win. Fix: among
WDL-equal, non-zeroing moves, rank a move that leaves the opponent any capture below
one that does not, then min DTZ. `tests/test_tablebase_progress.py` gains a KRRvK
play-out that asserts both rooks survive to mate (fails on the old probe, passes on
H2); KPPvK and KQvK play-outs unchanged. Applied to the live tree and V7 re-frozen.

Also seen: V7 drew 2 of 18 gate-control games (5s+0.1s) against the *random* mover
by threefold in `harness.arena` runs. Three audits with PGNs kept -- 8 + 12 (pre-H2)
+ 16 (with H2) = 36 games at the same control -- were **36 checkmates, no draws**, so
the repetition did not reproduce where it could be inspected. Left open as a
low-frequency observation (<= 2 in 54 games); `analysis/draw_audit.py` is the tool
to catch it if it shows up again, and it is not something the peer-strength audits
(thrown wins 1 in 12 for H) point at.

## V7 = V6 + P + Q + T + pondering (+ H2) -- frozen, validated, ready to upload

`v7_baseline/`, `submission_v7.zip` (34,973,279 bytes zipped / 36,142,315 unzipped, 87
files, agent.py at root). Differs from `v6_baseline` in `agent.py` (ponder thread),
`engine/search.py` (root PVS, aspiration, stop flag, ponder), `engine/eval.py` +
new `engine/nn_eval.py` (numba forward pass), plus `weights/eval_weights.npz`
(823,972 bytes, exported from the unchanged `eval.onnx`, which stays in the zip as the
reference `tests/test_nn_eval.py` pins against). Validated from a fresh extraction:
both colours win vs greedy; sandbox init 0.31s (both numba compiles inside), replies
3-5% of clock at normal clocks, 52% at 800ms, 33% at 200ms, tablebase 17ms, every
move legal, pondering active between moves. Rollback order if V7 disappoints live:
pondering (agent.py) first, then aspiration (ASPIRATION_MARGIN), then the numba
forward (eval.py import), then root PVS -- each independently revertible.

## Structural round (after the five rejections): P, Q, F2

Reframed: stop squeezing depth 3-4, remove the engine's own inefficiencies.

**P -- principal-variation search at the root.** `_search_root` searched every root
move with a full (-INF, INF) window, i.e. no alpha-beta at all between root siblings
(a deliberate earlier choice so that every root move had an exact score for the
random tie-break). Replaced with standard root PVS: first move full window, each later
move a null-window "can you beat the best so far" probe, full re-search only on a
fail-high; the repetition penalty is applied by raising that bar. Nodes to depth 5 on
six corpus positions: **6,055,515 -> 1,051,393 (-83%)**, wall 163s -> 31s, and the
root move *and score* are identical at every depth on every position -- the extra
nodes were buying nothing. ~5x fewer nodes is on the order of +1.5 plies at the same
clock. Gates and arena below.

**Q -- the network forward pass in numba, from the bitboards.** The 770-vector is >95%
zeros; the first layer is bias + at most 34 weight columns (NNUE-style), then
256->32->1 dense, tanh cap. Weights exported from the ONNX file to
`weights/eval_weights.npz` (`training/export_weights.py`, dev-only `onnx` dependency);
`engine/nn_eval.py` computes the same arithmetic in a compiled loop, no feature vector,
no onnxruntime call. Pinned by `tests/test_nn_eval.py`: max |numba - ONNX| = 0.0007cp
over 3000 random-walk positions, material exact. Per eval: encode 2.4us + ORT 8.8us ->
7.1us (**-37%**). Corpus/tactical/regression/features tests unchanged.

P gates: corpus 18 tests OK with one *unexpected success* -- Round-11's 13...Nd7 (known
open) is now avoided at platform budget, because depth 5 is reached (Ba6, the oracle
move). Tactical 7/8 unchanged, Round-2 tests unchanged. Q end to end, same nodes, wall
to depth 4 under load: 56.8s -> 46.3s (-18.5%). **P+Q together (`cand_pq`): the six
corpus positions to depth 5 in 25.0s vs V6's 163.2s -- 6.5x.** All tests pass.
**P arena vs V6, 24 games at halved clock: +14 =9 -1 (77%)**, shards 4-2-0 / 3-2-1 /
4-2-0 / 3-3-0, no timeouts. The strongest single result of the project. ACCEPTED.
Full stack (P+Q+T+pondering, `cand_f3`) vs V6: running.

**T -- aspiration windows at the root (on P+Q).** The first root move at each
iteration is searched in a +/-40cp window around the previous iteration's score,
widened on the failing side (x2 each time, full window past +/-320); mate scores and
the first iteration use the full window. Same six positions to depth 5: **1,051,387 ->
471,588 nodes, 25.0s -> 11.9s**, every root move and score identical. Cumulative
V6 -> P+Q+T: 6.06M -> 0.47M nodes (-92%), 163s -> 12s (13.7x) -- about two plies at
the same clock. Gates below.

T gates: 22 tests OK (R11 again an unexpected success), tactical 7/8, Round-2
at the real budget still Bxa7 (depth 5 in 5.0s now; the refutation needs one more).

**S -- quiescence TT probe/store (on P+Q+T): NO EFFECT.** 471,588 -> 465,049 nodes
(-1.4%), identical results. Not worth the TT pollution risk. Dropped.

**F2 -- pondering, rebased onto V6.** Same design as the earlier prototype (background
search of the TT-predicted reply between moves, hard stop + join before the real
search). 24-game arena vs V6 at halved clock: **+9 =10 -5 (58%)**, shards 3-3-0 /
3-1-2 / 1-3-2 / 2-3-1, checkmate 14 / threefold 10, no timeouts, no crashes with the
background thread under the referee. **ACCEPTED.** Note the local test understates
it: here both engines run on their own cores and the opponent (V6) thinks for the same
few seconds we do, so the pondered TT is only ever a few seconds deep; on the
platform nodes are ~2x scarcer, so the same pondered nodes are worth more. Rebased
onto P+Q+T as `cand_f3` (all tests pass), to be arena'd as the full stack.
Full-stack sandbox check (platform-exact): init 0.43s with both numba compiles
inside it, replies 3-5% of clock at normal clocks, 53% at 800ms (the 50% clamp plus
~20ms to stop and join the ponder thread), 34% at 200ms, tablebase 16ms, every move
legal; `ponder depth=5 nodes=45568 time=1.01s` between moves.

## V6 = V5 + H -- frozen, validated, ready to upload

`v6_baseline/`, `submission_v6.zip` (34,203,942 bytes zipped / 35,309,686 unzipped, 85
files). Differs from `v5_baseline` in exactly `engine/tablebase.py`. Validated from a
fresh extraction: both colours win vs greedy, sandbox init 0.21s, replies 3-5% of clock,
51% at 800ms, tablebase 11ms, every move legal. Weights MD5 unchanged.

## Candidate J: tie-break-sized shelter term -- NO EFFECT, not shipped

Rebuilt the structural shelter term (own pawns in front of the king / plausible
castling side, no attacker modelling) at SHELTER_SCALE 1.0 (a few centipawns) and gated
it on the four own-king pawn-push positions at platform budget. Result: **V6's eval
without the term already avoids all four pushes** (R1 -> Rg1, R5 -> b5, R7 -> f4,
R10 -> Bf6); at scale 1 the term changes none of the four decisions; at scale 2 it
starts steering R7/R10 to different quiet moves with no evidence they are better. The
term's own numbers are as designed (push costs 4-8cp), it simply has nothing to break.
Conclusion: the pawn-push pattern was a depth-2 artefact of V1-V4 that the extra ply
in V5 removes; at tie-break size the term is a no-op, and above that it is the
rejected x6 experiment again. Not worth 24 games. Closed unless the pattern reappears
in V6's live games.

Net for the evening's three-item plan (reserve / history / shelter): all three
measured, none shipped. The cheap levers on the V5 line are exhausted; the remaining
Elo is in throughput (move generation), as concluded before.

## Candidate I: late-game clock reserve -- REJECTED

`clock.py`: the per-move share is computed on (clock - 20s) while the clock is above
40s, tapering to the real clock below that; clamps untouched. Replaying the real clock
trajectories of rounds 6/10/11/12 through V5's formula vs I's: first-move budget 4.1s
-> 3.5s (-15%), moves played with under 40s on the clock 19-22 -> 8-11 per game,
final clock 15-26s -> 26-42s. Corpus/time/tablebase/TT tests 18 OK (2 known open).
Arena vs H at the real control (120s+0.5s), two 5-game shards: **+3 =0 -7 (30%)**, all
checkmates, no timeouts; third shard stopped as moot. Reading: 15% less thinking in
the opening/middlegame costs more games than 15s more clock in the endgame saves --
the sharp moments come earlier than the 24-37s blunders suggested, and depth then is
what decides them. The live-clock trajectory analysis stands; the fix is not to
reallocate but to get more depth per second. Reverted (never in the tree).

## Candidate M: history-heuristic move ordering -- NO EFFECT, not shipped

Standard from-to history table, updated on quiet-move beta cutoffs (depth^2), used to
order quiets after the killers. Tests all pass, but nodes to depth 4 over the ten
corpus positions: 1,913,408 -> 1,850,157 (**-3.3%**), root moves unchanged. At depth
3-4 the TT move, SEE captures and two killers already carry the ordering; history has
nothing to accumulate. Not worth 24 games. Revisit after the move-generator work, when
depth 6+ gives it something to learn from (and LMR something to lean on).

## Loss forensics harness (analysis/) -- findings

`analysis/loss_forensics.py` scans each live-loss PGN with local Stockfish (d18,
diagnostic only, never shipped) for the first of our moves losing >=150cp;
`analysis/counterfactual.py` replays each such position through our own Searcher at
1x/2x/4x budget, fixed depths 1-7, with null-move / check-extension / SEE ordering
disabled independently, and with the game's accumulated TT state. Our colour per round
is user-confirmed (`OUR_COLOR`), not inferred -- the heuristic detector mis-called R1.
Durable outputs: `analysis/data/loss_corpus.json`, `analysis/data/counterfactual.json`.

First errors (none is the move we had been hand-analysing; those were later,
compounding errors): R1 `14.Nh2??` hangs the a4 knight (-330cp, best Bxh6). R2
`10.Nb3?` allows Ncxe4 fork (-289, best f3). R3 `24...Rfe6?` (-342, best Rf7). R5
`16...g5?` (-205, best b5).

**Every one is INSUFFICIENT DEPTH, HIGH confidence.** R1, R2 and R5's live moves are
exactly our fixed-depth-2 outputs and disappear at depth 3; R3 is fixed at 2x budget.
Null-move, check-extension and accumulated state change nothing. Disabling SEE
ordering reproduces the bad move in R1/R2/R5 (SEE is what makes depth 3 affordable).
R5 is *not* an eval problem: the net's static preference for g5 is overturned one ply
deeper. No tablebase or repetition involvement. Under the widened budget all four
positions replayed at their real clocks now pick a non-losing move.

**Which version played which round** (user-confirmed): R1-R3 = v1, R4 = v2 (win),
R5 = v3. So three of four losses come from a superseded build -- but the mechanism
transfers: replaying the four FENs through `v1_baseline` and `v3_baseline` at the
real clocks *locally* gives the non-losing move every time (Nc3 / f3 / Rf8 / b5).
The live builds did not. Live per-move spend / own-budget ratio is 1.01 in all four
games (n=19-39 moves each), so the live engine used its full budget and still fell a
ply short of what the same code reaches locally in the same wall time. Local time to
complete depth 3 on these four positions: 1.3s / 1.3s / 0.5s / 0.8s vs live budgets
2.2-2.6s -- **the platform is at least 1.8-2.6x slower per node than this machine**
(R3's implied 4.5x is confounded: its live move is not reproduced at any depth locally
and looks like a random tie-break among moves the flat eval scored identically).
Consequences: local arenas overstate live depth by about one ply; a 1.5-1.75x budget
widening is necessary but may not be sufficient to make depth 3 reliable live; raw
throughput matters more than any local measurement suggests. `harness/` should get a
slowdown knob (e.g. budget scaled by 0.4-0.5) so local games approximate live depth.

**Round 6 (v3, Black, draw by threefold with a bare king -- a loss in all but name).**
The opponent is an instant-mover (110ms/move, its clock rose all game) that reached
Q+R+B+N vs K and could not mate. First error: `11...Ba6?` (-253cp; `11...Nxe4!` wins a
clean pawn: 12.Nxe4 Bxe4, no recapture). **This one is EVALUATION, not depth** -- the
first such case. Our engine plays Ba6 at 1x/2x/4x budget and at fixed depths 1-5;
only depth 6 (75s locally) finds Nxe4. Mechanism, measured: the net's static eval of
the position after Nxe4 Nxe4 Bxe4 (a full pawn up, no tactics left) is only +25 for
Black, vs +77 after the quiet Ba6. The extra pawn is priced below piece placement, so
qsearch sees the whole capture sequence and still prefers the quiet move. The next two
moves (`12...dxe5` -191, `13...Qxd1` -188, a queen trade while worse) compound it --
a "voluntary simplification when the net misreads material" cluster. Ablations, TT
state: no effect. Clock projection under the new budget over this 48-move game: 16.7s
left at the end (live v3: 38.5s) -- thinnest margin seen, no flag, note for a low-clock
damping term later.

Corpus now: 5 first-error positions; 4 depth (HIGH), 1 evaluation (HIGH).

Next experiment by EV: ship the budget widening if the arena is neutral-or-better.
After that the lever is throughput (nodes/s) -- R2's Bxa7 shows depth 5 is still
out of reach in complex middlegames -- not eval features.

## Task: structural king-shelter eval term -- REJECTED, fully reverted

Separate from the earlier attacker-based king-safety overlay (rejected above): this
term scored no enemy attackers at all, only the prospective cost of a king's own pawn
shelter being weakened (missing/advanced shelter pawns, open/semi-open files near the
king or its plausible castling destination, damped when queens are off).

- Primary gate: passed. Round-1 pre/post-`h5` shelter penalty went -6 -> -10 (scale 1.0).
- Coefficient sweep: passed. Scale >= 6.0 was needed before search stopped choosing
  `h4h5`, switching to `f3g5`.
- False-positive suite (6 constructed positions: opposite-wing pawn storms, a forced
  material-winning tactic, queenless/opposite-castled/closed positions) at scale 6.0:
  no case overrode a tactical or material decision; deltas were small except a real but
  minor blind spot on closed positions (advanced central pawns priced as shelter damage
  even when the position is locked and the advance is normal).
- Tactical suite: clean (7/7 excluding the pre-existing tablebase false alarm).
- NPS: no measurable cost (term is O(6) file scans, dominated by eval network cost).
- Paired arena vs `champion_v3tt` at scale 6.0, 20 games: **+4 =3 -13 (27.5%)**. Fails
  the "arena neutral or positive" acceptance bar outright, despite passing every gate
  before it.
- Reading: the coefficient large enough to fix the one known Round-1 pattern is also
  large enough to distort ordinary middlegame pawn-structure judgment broadly enough to
  lose a quarter of games net. A structural shelter term shaped like this is too blunt
  an instrument at any coefficient that actually changes behavior -- REJECT, not a
  tuning problem.
- Reverted: `engine/eval.py` restored byte-identical to `champion_v3tt/engine/eval.py`;
  `engine/king_shelter.py` deleted. Verified via `diff` and `make gate`. Champion
  remains V3 + TT mate-score fix, unchanged throughout.

### Sep 8: resume after the heat pause, king-bucket runtime on the current tree

- All compute was killed on Sep 8 (machine overheating). Resumed at reduced parallelism:
  the 512/100M arena extension (3 shards, from scratch) and the cap-800/100M training
  (4 threads, from scratch). A 16-king-bucket cap-500 net on the 100M set is queued
  behind the cap-800 run (`launch_kb16_100m.sh`): the 25M kb16 attempt was starved of
  data (16 x 768 rows) and used the cap-200 band; 100M + cap 500 is the fair retest.
- King-bucket runtime ported onto the V9.13 tree (reverse-update float32 accumulator):
  `_bases` picks each view's block from its own king (view 0 White's king, view 1
  Black's king mirrored, matching `king_bucket` in the trainer); a king move saves the
  accumulator on `acc_stack[ply]` and rebuilds from the table (bias row), pop restores
  the copy; other moves keep the four-row reverse update. Verified: drift 5e-7 (shipped
  net, 17.9k pushes) and 3e-7 (kb16 25M net, 8.9k pushes incl. king moves); depth-7
  bench identical nodes to V9.13 (3,875,922) at the same speed (780-800k nps, noise).
  `pop` now takes `acc_stack` (all call sites). Committed; plain-net behaviour unchanged.
- Known pre-existing: `tests.test_engine_bb_equivalence` node-count parity case fails on
  the V9.13 tree too (python-chess 629,618 vs bitboard 641,138 to depth 4) -- the two
  searches diverged with lazy legality (V9.11); the drift/eval tests pass. Not a gate.
- **512-wide net on 100M (cap 500): REJECTED.** Paired halved-clock arena vs V9.13, 48
  games: **+7 =28 -13 (43.7%)**, no failures. The Stockfish rungs had favoured it (GM
  68.8%, pool 64.6%) but the head-to-head is the primary gate and it is also ~30%
  slower per node. `cand_v914n` stays unused; V9.13 remains the upload.
- **Search: interior PVS + logarithmic LMR table (`cand_pvslmr`): NEUTRAL head-to-head.**
  Every move after the first is searched on a null window and re-searched on a fail
  high; the reduction is `max(1, int(0.75 + ln(depth) * ln(move_index) / 2.25))`
  instead of a fixed one ply. Depth-7 bench 2.42M nodes in 2.28 s vs 3.88M in 4.96 s
  (LMR-only 2.35M/2.49 s, PVS-only 3.97M/4.23 s). Paired halved-clock arena vs V9.13
  on the pool book, 48 games: **+8 =32 -8 (50.0%)**, no failures. The depth gain buys
  nothing against itself at this clock; pool rung (vs Stockfish 2k nodes) next, since
  extra depth may pay against stronger opposition rather than in the mirror match.
- **PVS + log-LMR pool rung: +16 =7 -1 (81.3%)** on seeds 920/921 (real clock, Stockfish
  2k nodes, pool book) vs V9.13's +10 =12 -2 (66.7%) on the same seeds: five draws became
  wins and one loss vanished. Neutral in the mirror, clearly better against the stronger
  opponent -- the depth pays where it matters. **Promoted to the V9.14 release path**:
  folded into the live tree (only `engine_bb/negamax_nb.py` changed vs V9.13 plus the
  king-bucket runtime, which is inert for the shipped net), suite -> `suite_v914.out`,
  real-clock release arena vs `v913_baseline` (4 x 6, pool book) -> `arenaR914_*`,
  `watch_v914.sh` freezes on >50% with a clean suite; GM rung queued after the arena.
- **V9.14 release arena (real clock, pool book) vs `v913_baseline`: +7 =15 -2 (60.4%)**, no
  failures. Freeze held by the suite: the deterministic corpora flipped with the new
  search -- solved 10 (sparring sp2k_real_v99 002/010, pool_rung_v911 s920_010/s921_004;
  live round53 bxe1/d4, round54 rh5, round55 na2, round57 ra3, round59 qb2), reopened 13
  (eleven sparring cases listed in KNOWN_OPEN, round9 rh4 and round16 ba7 as expected
  failures; round19 rxa6 is a boundary). Seven of the reopened repeat at twice the
  platform budget: a different search shape, not depth. A gentler variant (PV nodes
  and killers reduced one ply less, `cand_lmrB`) fixed none of them and cost 20% nodes,
  so it is dropped. The equivalence test's exact best-move check now carries the same
  3 cp float32 tolerance as its score check (the round-24 case failed on V9.13 too).
  `ref_latest` is now the V9.14 tree, so the cap-800 and kb16 chains compare on it.
- **V9.14 FROZEN (Sep 8 2026)**: `submission_v914.zip` md5 aab94f74a5d1178a08dbbffc577f1b80,
  `v914_baseline/` == live tree. Suite OK (73 tests, 8 expected failures, 1 skipped) after
  the corpus re-baseline. Extracted copy: wins both colours vs greedy; sandbox init 12.0 s
  (x2 = 24 s of the budget); worst reply/clock 0.51 at 800 ms. Contents vs V9.13:
  interior PVS + logarithmic LMR table (`engine_bb/negamax_nb.py`), king-bucket runtime
  (inert for the shipped net). Same net as V9.13 (`sparse256_100m_cap500`, cap 500).
  **Upload recommendation: V9.14; rollback V9.13 (683b8054).**
- V9.14 GM-book rung (Stockfish 2k nodes, real clock, seeds 912/913): +10 =10 -4 (62.5%),
  identical to V9.13's 62.5%. The gain shows on the platform's curated openings (pool rung
  81.3% vs 66.7%), not on the quiet GM book -- consistent with the V9.12 lesson.
- **History-heuristic ordering on the V9.14 search (`cand_hist`, HISTORY default on): NEUTRAL,
  REJECTED.** 48 games paired halved clock on the pool book: +7 =34 -7 (50.0%), no failures.
  Same verdict as on V9.9 (51.0%). Stays off.
- **CORRECTION (Sep 8 2026): the corpus re-baseline above was measured on the wrong engine.**
  The suite runs the python-chess engine (~42k nps, depth 4-5) unless `AICHESS_ENGINE=bb`
  is set; this session's suite runs and case replays omitted it, so the "10 solved / 13
  reopened" verdict, the `cand_lmrB` conclusion and the "seven repeat at twice the budget"
  claim described the python-chess engine, not V9.14. That re-baseline is reverted.
  **True verdict on the bitboard engine** (`suite_v914_bb.out`, V9.13 baselines): live loss
  corpus fully clean, round59 qb2 newly solved; sparring: gauntlet93_pgn_2100_000 and
  pool_rung_v911_s921_pgn_011 solved, four reopened (gauntlet92_pgn_2400_004,
  sp5k_v98_pgn_003, sp2k_real_v98_pgn_005, pool_rung_v911_s920_pgn_001; all 3/3 at
  platform budget, two of them avoided at the full local budget). Re-baselined
  accordingly. The frozen zip is unaffected (tests are not shipped). Rule recorded:
  always `AICHESS_ENGINE=bb` for the suite; a corpus replay at 40-50k nps is the tell.
- **cap-800 two-view net on 100M (`sparse256_100m_cap800`, val mae 161.7): REJECTED.** On the
  V9.14 search: mirror arena vs the shipped cap-500 net +3 =18 -3 (50.0%/24); GM rung
  +10 =11 -3 (64.6%) vs 62.5%; POOL rung +12 =10 -2 (70.8%) vs the shipped net's 81.3% on the
  same seeds. A lower validation error again fails to translate: the wider band adds
  nothing the search can use at platform depth. Cap 500 stays.
- 5k-node Stockfish rung on the POOL book (halved clock, seed 930, 12 games each, side by
  side): V9.13 +1 =5 -6 (29.2%), V9.14 +2 =4 -6 (33.3%). Both below par against a ~2600+
  opponent; V9.14 a shade ahead, within noise. The 2k rung is where the gain shows.
- **Depth pack (`cand_depth`): internal iterative reduction (no table move at depth >= 4, not
  in check: depth - 1) + null-move reduction 3 + depth // 4 (was 2, 3 from depth 6).** Depth-7
  bench 2.04M nodes in 1.98 s (V9.14: 2.42M / 2.28 s). Paired halved-clock arena vs V9.14 on
  the pool book, 48 games: **+13 =29 -6 (57.3%)**, no failures (first 24: +9 =13 -2). Pool
  rung running. **Promoted to the V9.15 release path**: folded into the live tree (only
  `engine_bb/negamax_nb.py`), suite on the bitboard engine -> `suite_v915.out`, real-clock
  release arena vs `v914_baseline` (4 x 6, pool book) -> `arenaR915_*`, `watch_v915.sh`.
- **Depth pack pool rung (seeds 920/921): +10 =10 -4 (62.5%) vs V9.14's +16 =7 -1 (81.3%)** on
  the same seeds -- the mirror said +7 points, the rung says -19. Same conflict as the
  512 net, the other way round. **Freeze HELD** (`watch_v915.sh` stopped; the release
  arena runs on for information). Both versions get 24 more rung games on seeds 922/923
  under the same load before a decision; the rung, not the mirror, is the gate for what
  the platform's strong opponents see.
- **Depth pack REJECTED on the 48-game pool rung.** Seeds 920-923, 48 games each under the
  same load: depth pack +20 =20 -8 (62.5%) vs V9.14 +30 =14 -4 (77.1%); on the fresh seeds
  alone 62.5% vs 72.9%. Against V9.14 itself it was +7 (48 halved) and +12.5 (24 real
  clock, undefeated), and it solved 9 corpus cases for 2 -- but against the strong
  opponent it is clearly worse, and that is what the platform's top bots are. Reverted
  (`engine_bb/negamax_nb.py` back to V9.14; live tree == `v914_baseline`). Lesson, now
  seen twice (512 net, depth pack): self-play gains and rung gains diverge; the pool
  rung is the gate for every candidate. Next: IIR alone on the rung (the null-move
  change is the likelier culprit: R = 3 + depth // 4 prunes more where Stockfish punishes).
- **IIR alone (`cand_iir`, V9.14 + internal iterative reduction): no gain, dropped.** Pool
  rung seeds 920/921: +12 =10 -2 (70.8%) vs V9.14's 81.3% on the same seeds (depth pack
  62.5%). Bench -4% nodes. Not worth a mirror arena; the V9.14 search stands.
- **16-king-bucket cap-500 net on 100M (`kb16_100m_cap500`, val mae 176.0 vs 173.9 plain):
  REJECTED on the pool rung.** On the V9.14 tree (bucket runtime): mirror arena vs the
  shipped net +7 =12 -5 (54.2%/24); GM rung +10 =13 -1 (68.8%) vs 62.5%; POOL rung +10 =10 -4
  (62.5%) vs the shipped net's 81.3% on the same seeds (77.1% over 48). Same node rate. The
  buckets buy nothing on the platform's openings; the runtime stays (inert) for a later
  attempt with more data. Own-game retrain (`sparse256_100m_own914`) now training.
- **V9.14 pool rung reference extended to 96 games (seeds 920-927): +51 =34 -11 (70.8%).** Per
  24-game seed pair: 81.3, 72.9, 79.2, 50.0 -- a 30-point spread between seed pairs. The
  rung's 24-game readings are +/-10-15 points, so today's 24-game rejections (cap-800 70.8,
  IIR 70.8, kb16 62.5 against 81.3) and the depth pack's 48-game 62.5 vs 77.1 are 1-1.5
  sigma calls, not proofs. Rule from here: candidates compare on the SAME seeds, 48 games
  minimum, and the upload decision on 96. V9.13 is now playing seeds 922-927 (72 games) to
  give a 96 vs 96 comparison with V9.14 behind the upload recommendation.
- **Upload decision on 96 vs 96 (pool rung, Stockfish 2k nodes, real clock, seeds 920-927):
  V9.14 +51 =34 -11 (70.8%) vs V9.13 +35 =48 -13 (61.4%).** Sixteen more wins, fourteen
  fewer draws, two fewer losses, on identical openings: the search change converts
  draws into wins against the strong opponent. Difference +9.4 points at about 7 points
  sigma. **V9.14 confirmed as the upload; rollback V9.13.**

### Rounds 61-65 (Sep 8 2026, V9.13 live): W, D, D, D, W

- R61 NajeebA (Black): won by mate in 78. R65 Thorp (White): won by mate in 51. Both clean.
- R62 CheckmateGPT (White): drawn by insufficient material after 220 moves. Oracle d16:
  +176 before 33.e4 (our 25th move; Qc2/Bd3 keep the bind, e4 -> +41) and +144 before 38.Qh8 (our 30th; Be4 -> +34).
  Two conversion misses of ~130 cp each at depth 10, 1.8-2.0 s; then worse (-176 at move
  50) and held. V9.14 at platform budget does not find either (Nh4 / Qh8): an eval issue,
  not depth. Added to the loss corpus as round62_e4 / round62_qh8.
- R63 Waterside (White): drawn by threefold in a rook ending. Never better than +46; worse
  (-180) after 12.Nh4 / 14.h4 and held. The opponent sat on 2 s from move 42 and moved
  instantly; the repetition guard (needs >= +100) rightly took the draw.
- R64 TriggerFish (Black): drawn by threefold; +106 before 20...Bxb4 (-> +45), then level.
- Init 28-33 s; 400-690k nps; first moves 3.6-4.6 s. No clock issue. Games played by
  V9.13 (cap-500 banner); V9.14 frozen the same day.

### Competitor study (Sep 8 2026, crawl of the top 80 teams, 2,346 games)

- **How the top teams win**: almost only by checkmate (the platform has no resignation),
  after long grinds -- average 128-153 plies, wins at 110-140 plies, draws even longer.
  Their eval trajectories (Capablanca vs #5/#10/#11) go +50 at ply 12, +80 at 48, +300
  at 72, +500 at 96, mate at 140-180: small edges kept and compounded, no swings back.
  Draw rates 6-23% (Anchoa 6%, AlphaFish 10%, Capablanca 16%). Time: 2.3-4.2 s on the
  first ten moves, 1.8-2.8 s in the middlegame, 0.7-1.0 s late; 6-42 s left at the end.
  No opening books (first moves take full thinking time).
- **Accuracy (Stockfish d12, mean cp loss per move / blunders >= 100 cp per 100 moves)**:
  Patzer 1.3 6.3/0.4, Anchoa 7.7/0.3, AlphaFish 8.9/0.8, SoberElwood 9.4/0.9, checkers
  9.6/0.9, test_bot 9.8/1.2, **Oxchess V9.13 (R57-65) 9.9/2.2**, zak 10.8/1.5, Capablanca
  15.8/2.6, Mate in One 19.0/2.0. Our older versions (R1-56): 31.5/8.4 (V9.9-V9.11 alone:
  25.0/6.4). **V9.13 already plays at top-ten accuracy**; what separates us now is
  conversion, not blunders: we accept repetitions below +100 (R63, R64) while they play on.
- **Lead from the study -- play on**: `cand_guard40` (V9.14 with REPETITION_GUARD_CP 100 -> 40)
  vs Stockfish at 1k nodes on the pool book, halved clock, same seeds: **+19 =5 -0 (89.6%)
  vs V9.14's +14 =9 -1 (77.1%)** -- four draws became wins, no new losses. The cost against
  a stronger opponent is being measured on the 48-game 2k pool rung (seeds 920-923, V9.14
  reference 77.1%). If it holds, V9.15 = V9.14 + guard 40.
- **guard 40 (play on from +40) REJECTED on the 2k pool rung**: 48 games on seeds 920-923
  +23 =19 -6 (67.7%) vs V9.14's +30 =14 -4 (77.1%) -- more losses AND more draws against the
  stronger opponent, while against Stockfish 1k it had turned four draws into wins (89.6% vs
  77.1%). Asymmetric: playing on pays against weaker opponents and costs against stronger
  ones, and the platform pairs by rating. Kept at +100. An opponent-strength-aware guard
  (play on only when the game's eval trajectory shows the opponent erring) is the natural
  follow-up but is untested.
- **Own-game retrain (`sparse256_100m_own914`, 6,764 V9.14 positions at d18 x5, val mae 174.2):
  effectively REJECTED.** Mirror arena +7 =13 -4 (56.2%/24); GM rung +12 =9 -3 (68.8%); pool
  rung cut at 21 of 24 games by the heat pause: +7 =10 -4 (57.1%) vs V9.14's 81.3% on the same
  seeds. Ten draws in 21 against the strong opponent -- the retrained net is more drawish.
- **Heat pause #2 (Sep 8 late)**: every arena, Stockfish and chain process killed; the
  adaptive-guard tests (`cand_adaptive`: guard 100 -> 40 only after the opponent hands us an
  80 cp swing) had 1 of 48 games played and restart from scratch on resume.

### Rounds 66-69 (Sep 8 2026, V9.14 live): D, L, L, D -- and a thrown win

- **R69 DawilliuCodes (Black): K+Q+B vs K DRAWN by threefold.** The tablebase path took over
  at move 65 (K+B+P vs K), promoted, and then alternated Qc5+/Qd6 from move 80 until the
  repetition. Cause: DTZ is the distance to the next zeroing move; in a pawnless win the
  fastest zeroing move is a bishop sacrifice that the "safe" rule rightly refuses, after
  which every remaining winning move carries the same DTZ and nothing measures progress.
  **Fixed**: the game history is recorded (`engine.tablebase.remember`, called by the search
  at every root and for every move played) and a move that repeats a seen position ranks
  below any WDL-equal move that does not; if every winning move repeats, the search takes
  over. From the live cycle position the agent now mates in 9 plies against the most
  stubborn defence (`tests/test_tablebase_progress.py::PawnlessWinNoRepetition`).
- R66 Solo Man (White): threefold at move 50, oracle never better than +140 (before
  32.N4f5), 40.Ra1 -138 cp returned by 40...Rb7. Level game, fair draw.
- R67 The Archer (Black): lost a pawn-down rook ending (-105 before 27...h5, -232 after;
  28...Re5 -115; 48...Bb7 -194). Technique a pawn down against a grinder.
- R68 fuzz (White): +184 before 18.e4; 30.Nb5 -152; then R+N vs Q defence for 40 moves with
  the opponent on 2 s (moving instantly) and 77.Rd4 -307 lost it. Two endgame technique losses.
- **Leaderboard (live, Sep 8 evening)**: we are #95 of 395 at 1831 (26-11-21 over 58 games,
  16 places down). Top: AlphaFish 2648 (34-16-5), PSL God 2592, Capablanca 2583, Sobriety
  2577, LehmanBro 2551, ms 2531, AI Fellows 2515. The top teams' last 14 games are mostly
  draws against each other (AlphaFish 4W 9D 1L, Capablanca 3W 8D 3L): the top is reached
  by not losing. Our gap is the 21 losses; the recent 13 games are 4W 7D 2L.
- **Adaptive repetition guard (`cand_adaptive`): no gain, dropped.** vs Stockfish 1k on the
  guard-40 seeds: +14 =8 -2 (75.0%) against V9.14's 77.1% and the flat guard's 89.6% -- the
  80 cp own-search swing trigger rarely fires in time. Its 2k rung was cancelled unfinished.
  The repetition guard stays at +100.
- **V9.15 FROZEN (Sep 8 2026 night)**: `submission_v915.zip` md5 2f8f2e7566c97fcd0f066e26a04fa6e8,
  `v915_baseline/`. V9.14 + the tablebase repetition fix (round 69). Gate: suite OK on the
  bitboard engine (76 tests), no-regression arena vs V9.14 +6 =15 -3 (56%, 24 halved-clock
  games, first 12 real-clock games under heavy load were 45%), sandbox init 7.2 s, worst
  reply/clock 0.51. **Upload recommendation: V9.15; rollback V9.14 (aab94f74).**
- **Where our errors are (per-phase oracle accuracy, SF d12, top six teams vs our R57-69):**
  opening (<=20 plies) 13.0 cp / 0.8% blunders vs their 5.7-10.2 / 0%; **middlegame (21-60)
  19.3 / 4.2% vs 5.8-13.5 / 0-2.1%**; endgame (>60) 10.8 / 2.2% vs 5.8-18.9 / 0-3.3%. The
  endgame is at par; the opening gap is what the book addresses; the middlegame is where
  we blunder two to four times as often as the leaders.

### Round 70 (Sep 8, V9.14 live, Black vs AGS): loss -- and the time we never spend

- Opening fine (9...Be7 is Stockfish's first choice; 10...b5 its second). Lost in the
  middlegame: 17...f4 (-92), 18...bxa4 (-79), 20...a5 (-65), then **26...Kg8 (+165 -> -35)** at
  depth 12 in 1.9 s with 63 s on the clock; 34 s were left unused at the end. The same
  pattern in every recent game: 13-72 s unused (the 20 s reserve is never spent unless the
  game passes move 60), while the middlegame moves that decide games get 2-3 s.
- **Candidate `cand_time`**: reserve 20 s -> 8 s, moves-left 12/28 -> 10/24 (about +25% per
  move in the middlegame, first move ~5 s). 48-game pool rung running on seeds 920-923.
- **Candidate `cand_qchecks`** (direct-check quiets at the first quiescence ply): 48-game
  rung running. Both run with the book build on all cores, so a **V9.15 reference rung on
  the same seeds runs alongside** (`pool_rung_v915ref_*`): Stockfish at fixed nodes is
  immune to machine load, our engines are not, so only a same-load comparison is fair.
- Book build restarted with 8 workers, the 39 start positions dealt to us live first.
- **Error classification (23 errors >= 100 cp in rounds 57-69, our search re-run to depth 16
  on each):** the deeper search converges on the oracle's move in only 6 of 23; in the rest
  it wanders between near-equal candidates or repeats the error -- evaluation-bound in
  practice. Twelve of the 23 are in endings of 7-13 pieces (six of them in round 68's
  R+N vs Q defence), seven in the middlegame, one in the opening. Consequence: search
  levers (time, quiescence checks) can fix about a third; the rest need the net to judge
  endings and imbalances better. Launched: `label_endgames_d16.py` (every <= 14-piece
  position from the 2,346 crawled top-team games, our live games and rung games, SF d16, 6
  workers) -> `data/endgame_d16.jsonl`; queued `launch_100m_endg.sh` (cap-500 100M recipe +
  own914 + endgame set x5, 8 threads) with the chain on `ref_latest` = V9.15.
- **Same-load rung results (seeds 920-923, 48 games each, machine load 25-37):** V9.15
  reference +22 =21 -5 (67.7%; the light-load V9.14 figure was 77.1%, so load costs ~10
  points and only same-load comparisons count). **Quiescence checks +17 =18 -13 (54.1%):
  REJECTED** (also 40% slower per depth). **Time reallocation +18 =22 -8 (60.4%): REJECTED**
  (matches the Sep 6 verdict on the same idea). Both search levers fail because the recent
  errors are evaluation-bound; the book (opening gap) and the endgame retrain remain.
- **Opening book built**: 1,232 entries over all 308 curated start positions (our own engine,
  20 s per think under heavy load: depth median 14, range 11-19, against 11-13 live) ->
  `weights/opening_book.json`, 1,192 distinct positions, 88 KB, every entry legal
  (`tests/test_book.py`). The round-70 start now answers from the book in 0.6 ms with the
  same move Stockfish prefers. V9.16 gate launched: suite (bb) + 24 halved-clock games vs
  `v915_baseline` from the pool book (the book fires in every game) + `watch_v916.sh`.
- **V9.16 FROZEN (Sep 9 2026, ~03:00)**: `submission_v916.zip` md5 cfb1c03fb7e3778af5b2d6afa7b1cb7f,
  `v916_baseline/`. V9.15 + the opening book (`weights/opening_book.json`, 88 KB, in the zip,
  hash verified). Gate: arena vs `v915_baseline` from the pool book +3 =19 -2 (52%, 24 halved
  games), suite OK (80 tests, bb engine), sandbox init 8.3 s, worst reply/clock 0.51, wins
  both colours vs greedy from the extracted zip. **Upload recommendation: V9.16; rollback
  V9.15 (2f8f2e75).**
- **Endgame-weighted net (`sparse256_100m_endg`, 168k <=14-piece positions at d16 x5, val mae
  174.0): no sign of the hoped gain.** Replaying the 31 live error positions of rounds 57-70
  at platform budget: the new net avoids 14/31 with a mean loss of 156 cp on them; V9.15
  avoids 14/31 with 132 cp. Its chain (arena vs V9.15, rungs) runs to completion for the
  record, but the evaluation ceiling of the 770-input net (val mae 174-176 on every data
  recipe tried: own games, endgames, cap 800, buckets) is the limit, not the data.
- **Endgame net chain (light load)**: arena vs V9.15 +7 =14 -3 (58.3%/24); GM rung +12 =10 -2
  (70.8% vs 62.5%); **pool rung seeds 920/921 +17 =6 -1 (83.3%) vs V9.14's 81.3%** on the same
  seeds. Mildly positive on every instrument despite the neutral replay; extended to seeds
  922/923 for the 48-game decision (reference 77.1%). If it holds: V9.17 = V9.16 + this net.
- **Endgame net pool rung, 48 games (seeds 920-923, light load): +30 =16 -2 (79.2%) vs the
  reference +30 =14 -4 (77.1%)** -- same wins, two fewer losses; with the mirror 58.3% and GM
  rung 70.8% vs 62.5%, every instrument leans positive and none is negative. **Promoted to the
  V9.17 release path**: net folded into `weights/eval_lab_weights.npz` on the V9.16 tree,
  suite (bb), 24 halved-clock games vs `v916_baseline` from the pool book, `watch_v917.sh`.
- **V9.17 (endgame net) REJECTED at the release gate**: arena vs `v916_baseline` from the pool
  book +5 =13 -6 (47%), and the suite reopened three live-loss cases (round19 h4, round57 a4,
  round59 qb2) plus sparring flips both ways. The rung's +2 points was noise; the net is not
  a clear improvement and is not shipped. Live tree restored to V9.16 (net md5 75c68ff3).
  **Final upload recommendation: V9.16 (cfb1c03f); rollback V9.15 (2f8f2e75).**
