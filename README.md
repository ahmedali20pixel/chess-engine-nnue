# chess-engine-nnue

A chess engine written in Python for the 2026 [AI Chessathon](https://aichessathon.com), an
inter-university competition where each team submits one file — `agent.py`, exposing
`get_move(fen, time_left_ms) -> str` — and the platform plays it against other teams' engines on a
fixed cadence.

The constraints shape everything here: **one CPU core, 2 GB of RAM, no network, no GPU, a 50 MB
submission, 120 seconds plus 0.5 s per move for a whole game, and a pure-Python stack** (numpy,
numba, python-chess, torch for offline training only). Shipping an existing engine is
disqualification, so the move generator, the search and the evaluation network are all written and
trained here from scratch.

The final build reaches **500,000–700,000 nodes per second on a single core** and searches 11–14
plies in a 2-second middlegame move.

## Results

Everything below was measured locally against full-strength Stockfish capped to a fixed node count
per move, playing from the competition's own curated opening positions, with each engine on the
real tournament clock.

| Measurement | This engine | Previous build |
|---|---|---|
| vs Stockfish @ 2,000 nodes/move, 96 games each, same openings | **70.8%** (+51 =34 −11) | 61.4% (+35 =48 −13) |
| Mean centipawn loss per move (Stockfish depth 12) | **9.9** | 31.5 |
| Blunders ≥ 100 cp per 100 moves | **2.2** | 8.4 |

The accuracy figures put it level with the top ten teams in the field, who ranged from 6.3 to 19.0
centipawns of mean loss per move over the same analysis — see
[the competitor study](PROGRESS.md) for the per-team breakdown and how the games were sampled.

## Running it

```bash
make setup          # uv sync
make play           # one full game against a baseline, real time control
make arena          # 20 fast games, prints a score
make suite          # the full behavioural test suite (80 tests)
make gate           # ruff, mypy strict, and two games that must finish cleanly
make zip            # build the submission with agent.py at the root
```

`harness/` mirrors the platform's protocol, clock and resource limits, so a local result means
something. It came with the competition's starter kit and is deliberately unmodified.

## How it works

**Move generation** — [`bitboard/core.py`](bitboard/core.py) is a bitboard engine written as flat
numpy state compiled by numba: magic-free sliding attacks, staged generation, make/unmake with an
undo stack. Every jitted function is warmed at import so compilation lands in the 60-second startup
budget instead of on the clock. Correctness is pinned by perft and by differential testing against
python-chess.

**Search** — [`engine_bb/negamax_nb.py`](engine_bb/negamax_nb.py), compiled end to end:

- iterative deepening with aspiration windows and principal-variation search
- a 4-million-entry array transposition table, probed before move generation so a cutoff on the
  table move skips generation and ordering entirely
- null-move pruning with an adaptive reduction, late-move reductions on a logarithmic
  depth × move-index table, futility and reverse-futility pruning, check extensions
- lazy legality: pseudo-legal moves are ordered and tested for legality only when played, which was
  worth about 50% more nodes per second
- quiescence search ordered by static exchange evaluation with delta pruning, plus a horizon
  stalemate check ([`engine_bb/qsearch_nb.py`](engine_bb/qsearch_nb.py))
- pondering on the opponent's clock in a background thread

**Evaluation** — a 770-input network (768 piece-square features, side to move, material) with a
256-unit hidden layer, evaluated incrementally: [`engine_bb/accumulator.py`](engine_bb/accumulator.py)
keeps the first layer's pre-activation on the position in float32 and updates the handful of changed
weight columns on each make, reversing them on unmake, so a node costs a few dozen adds rather than
a full forward pass. The network sees every position from the side to move and outputs a bounded
correction (±500 cp, `tanh`) on top of a material baseline, which keeps it from overriding material
with positional noise.

Training is in [`training/train_sparse.py`](training/train_sparse.py): 100 million Lichess positions
plus grandmaster games, self-play and the engine's own tournament games, all labelled by Stockfish at
depth 18 and fitted to a win-probability loss. Stockfish is used **only offline, as a labelling
oracle and sparring partner** — nothing from it ships in the submission, as the rules require.

**Endgames** — Syzygy tablebases for every 3- and 4-piece ending plus rook-and-pawn versus rook, with
a probe policy in [`engine/tablebase.py`](engine/tablebase.py) that prefers progress: among moves that
preserve the result it avoids repetitions and sacrifices, because distance-to-zeroing alone will
happily shuffle a won king-and-queen ending into a threefold draw. It did exactly that in a rated
game, which is now a regression test.

**Opening book** — [`weights/opening_book.json`](weights/opening_book.json), 1,192 positions built by
letting this engine analyse the competition's curated start positions for 20 seconds each,
reaching several plies deeper than it can at tournament speed, and caching its own conclusions.

## How it was tested

The engineering discipline is the point of this repository, more than any single feature. Most ideas
that looked good failed, and the testing is what caught them.

- **Paired arenas** from fixed opening sets, both colours, so a result is not an artefact of the
  openings or of one side's advantage.
- **Graded opponents**: full-strength Stockfish limited to 1,000 / 2,000 / 5,000 nodes per move.
  Self-play improvements turned out to diverge from improvements against a strong opponent — twice a
  change won convincingly against the previous build and then lost 15 points against Stockfish — so
  the graded ladder became the gate for every candidate.
- **Regression corpora**: every position where a rated game went materially wrong, mined by
  [`analysis/loss_forensics.py`](analysis/loss_forensics.py), replayed at the platform's effective
  time budget. [`tests/test_loss_corpus.py`](tests/test_loss_corpus.py) and
  [`tests/test_sparring_corpus.py`](tests/test_sparring_corpus.py) hold 99 such cases and fail if a
  build starts repeating an old mistake.
- **Equivalence testing**: an earlier python-chess implementation ([`engine/`](engine)) is kept as a
  reference, and [`tests/test_engine_bb_equivalence.py`](tests/test_engine_bb_equivalence.py) checks
  the fast engine agrees with it on root scores and best moves at fixed depth.
- **Sample discipline**: the graded ladder reads ±10–15 points per 24-game sample, so candidates are
  compared on identical opening seeds, 48 games minimum, and release decisions on 96 — under the same
  machine load, since a loaded machine costs about 10 points and the node-limited opponent is immune
  to it.

[`PROGRESS.md`](PROGRESS.md) is the full engineering ledger: 2,800 lines covering every version, the
measurement behind each release, and — more usefully — every rejected candidate with the numbers that
killed it. Wider nets, more capacity, king-bucketed features, extra training data, more aggressive
pruning, several time-management schemes and two repetition policies were all built, measured and
dropped.

## Repository layout

```
agent.py              the submission entry point: get_move(fen, time_left_ms)
bitboard/             bitboard move generation (numba)
engine_bb/            the shipped engine: search, evaluation, accumulator, book, tablebases
engine/               earlier python-chess engine, kept as a correctness reference
training/             dataset construction, labelling and network training
analysis/             game forensics, draw audits, tactical suites, opponent study
tests/                80 tests: perft, differential, equivalence, regression corpora
harness/              the competition's local protocol/clock harness (unmodified)
baselines/            opponents to play against
weights/              trained network weights and the opening book
PROGRESS.md           the engineering ledger
```

Two things are deliberately absent. The Syzygy tablebase files (33 MB of generated data) and the
training datasets (15 GB of labelled positions) are not in version control; the repository holds
the code that builds and consumes them. Without the tablebases the engine simply searches those
endings instead of looking them up.

## Credit and license

The harness, baselines and project scaffolding come from the competition's
[starter kit](https://github.com/advitrocks9/aichessathon-starter) by Advit Arora, MIT licensed. The
engine, evaluation network, training pipeline, analysis tooling and tests are my own work. The
project is MIT licensed; see [LICENSE](LICENSE).

Development was done with [Claude Code](https://claude.com/claude-code) as a pair programmer, which
is why the commit history carries co-author trailers.
