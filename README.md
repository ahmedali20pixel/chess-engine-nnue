# chess-engine-nnue

A chess engine written in Python for the 2026 [AI Chessathon](https://aichessathon.com), an
inter-university competition in which each team submits a single file, `agent.py`, exposing
`get_move(fen, time_left_ms) -> str`. The platform then plays the submitted engines against one
another on a fixed cadence.

The competition's constraints govern every design decision in this repository: one CPU core, 2 GB
of memory, no network access, no GPU, a 50 MB submission, a clock of 120 seconds plus 0.5 seconds
per move for an entire game, and a fixed Python stack of numpy, numba, python-chess and torch, the
last being available for offline training only. Submitting an existing engine constitutes
disqualification, so the move generator, the search and the evaluation network were all written and
trained for this project.

The engine sustains between 500,000 and 700,000 nodes per second on a single core, and reaches a
depth of 11 to 14 plies in a two-second middlegame move.

## Results

The figures below were measured locally against full-strength Stockfish restricted to a fixed node
count per move, playing from the competition's own curated opening positions, with both engines on
the tournament time control.

| Measurement | This engine | Previous build |
|---|---|---|
| vs Stockfish at 2,000 nodes per move, 96 games each, identical openings | **70.8%** (+51 =34 −11) | 61.4% (+35 =48 −13) |
| Mean centipawn loss per move, assessed at Stockfish depth 12 | **9.9** | 31.5 |
| Errors of 100 centipawns or more, per 100 moves | **2.2** | 8.4 |

Across the same analysis, the ten highest-ranked teams in the competition recorded between 6.3 and
19.0 centipawns of mean loss per move, which places this engine within that range.
[`PROGRESS.md`](PROGRESS.md) documents the per-team breakdown and the sampling method.

## Running it

```bash
make setup          # uv sync
make play           # one full game against a baseline, on the tournament clock
make arena          # 20 fast games, reporting a score
make suite          # the behavioural test suite (80 tests)
make gate           # ruff, mypy strict, and two games that must complete cleanly
make zip            # build the submission, with agent.py at the archive root
```

The `harness/` directory reproduces the platform's protocol, clock and resource limits, so that
local results transfer to the competition. It forms part of the competition's starter kit and
remains unmodified.

## Design

**Move generation.** [`bitboard/core.py`](bitboard/core.py) implements a bitboard position as flat
numpy arrays compiled by numba, with magic-free sliding attacks, staged generation, and make and
unmake operations over an undo stack. Every compiled function is exercised once at import, so that
compilation occurs within the 60-second startup allowance rather than on the game clock. Correctness
is established by perft enumeration and by differential testing against python-chess.

**Search.** [`engine_bb/negamax_nb.py`](engine_bb/negamax_nb.py) is compiled in its entirety and
combines:

- iterative deepening with aspiration windows and principal variation search;
- a transposition table of four million entries, probed before move generation, so that a cutoff on
  the stored move avoids generating and ordering the position's moves altogether;
- null-move pruning under an adaptive reduction, late move reductions drawn from a logarithmic table
  indexed by depth and move number, futility and reverse futility pruning, and check extensions;
- deferred legality testing, in which pseudo-legal moves are ordered and verified only when played,
  which yielded approximately 50 per cent more nodes per second;
- a quiescence search ordered by static exchange evaluation with delta pruning, together with a
  horizon stalemate test ([`engine_bb/qsearch_nb.py`](engine_bb/qsearch_nb.py));
- pondering on the opponent's clock in a background thread.

**Evaluation.** The network takes 770 inputs, comprising the 768 piece-square features, the side to
move and the material balance, and passes them through a hidden layer of 256 units. It is evaluated
incrementally: [`engine_bb/accumulator.py`](engine_bb/accumulator.py) maintains the first layer's
pre-activation on the position in float32 and updates only the weight columns affected by a move,
reversing them on unmake, which reduces the cost of evaluating a node from a full forward pass to
several dozen additions. The network observes every position from the perspective of the side to
move and produces a bounded correction, limited to ±500 centipawns by a hyperbolic tangent, upon a
material baseline, so that positional judgement adjusts the material assessment without
overwhelming it.

Training is implemented in [`training/train_sparse.py`](training/train_sparse.py), over 100 million
Lichess positions supplemented by grandmaster games, self-play and the engine's own tournament
games, each labelled by Stockfish at depth 18 and fitted to a win-probability objective. Stockfish
was used offline, as a labelling oracle and as a sparring partner. No part of it is present in the
submission, in accordance with the competition rules.

**Endgames.** The submission carries Syzygy tablebases for all three- and four-piece endings,
together with rook and pawn against rook. The probe policy in
[`engine/tablebase.py`](engine/tablebase.py) favours progress: among the moves that preserve the
theoretical result, it declines both repetitions and sacrifices, since the distance-to-zeroing
metric considered alone permits a won king and queen ending to be shuffled into a draw by threefold
repetition. That outcome occurred in a rated game and is now covered by a regression test.

**Opening book.** [`weights/opening_book.json`](weights/opening_book.json) holds 1,192 positions,
obtained by allowing the engine to analyse each of the competition's curated starting positions for
twenty seconds, which reaches several plies beyond what the tournament clock permits, and recording
the conclusions for retrieval during play.

## Testing

The testing apparatus is the most substantial part of this repository. Most candidate improvements
were discarded after measurement, and the methods described here are what distinguished the genuine
gains from the apparent ones.

- **Paired arenas** from fixed opening sets, with each engine playing both colours, so that a result
  cannot be attributed to the openings or to the advantage of moving first.
- **Graded opponents**, consisting of full-strength Stockfish restricted to 1,000, 2,000 or 5,000
  nodes per move. Improvements measured in self-play proved to diverge from improvements against a
  strong opponent: on two occasions a change defeated the previous build convincingly and then
  scored fifteen points lower against Stockfish. The graded ladder consequently became the gate
  through which every candidate had to pass.
- **Regression corpora**, assembled by [`analysis/loss_forensics.py`](analysis/loss_forensics.py)
  from every position at which a rated game deteriorated materially, and replayed at the platform's
  effective time budget. [`tests/test_loss_corpus.py`](tests/test_loss_corpus.py) and
  [`tests/test_sparring_corpus.py`](tests/test_sparring_corpus.py) together hold 99 such cases and
  fail whenever a build resumes an error made previously.
- **Equivalence testing** against an earlier python-chess implementation ([`engine/`](engine)),
  retained as a reference; [`tests/test_engine_bb_equivalence.py`](tests/test_engine_bb_equivalence.py)
  verifies that the compiled engine agrees with it on root scores and best moves at a fixed depth.
- **Sample discipline.** The graded ladder varies by 10 to 15 percentage points across a 24-game
  sample. Candidates are therefore compared on identical opening seeds over a minimum of 48 games,
  and release decisions rest on 96. Comparisons are conducted under equal machine load, since heavy
  load costs roughly 10 percentage points while the node-limited opponent is unaffected by it.

[`PROGRESS.md`](PROGRESS.md) is the engineering ledger for the project, running to some 2,800 lines.
It records each version, the measurements supporting every release, and, of greater practical value,
each rejected candidate together with the figures that ruled it out. Wider networks, additional
capacity, king-bucketed features, further training data, more aggressive pruning, several
time-management schemes and two repetition policies were all implemented, measured and withdrawn.

## Repository layout

```
agent.py              the submission entry point: get_move(fen, time_left_ms)
bitboard/             bitboard move generation, compiled with numba
engine_bb/            the submitted engine: search, evaluation, accumulator, book, tablebases
engine/               an earlier python-chess engine, retained as a correctness reference
training/             dataset construction, labelling and network training
analysis/             game forensics, draw audits, tactical suites, opponent study
tests/                80 tests: perft, differential, equivalence and regression corpora
harness/              the competition's local protocol and clock harness, unmodified
baselines/            reference opponents
weights/              trained network weights and the opening book
PROGRESS.md           the engineering ledger
```

Two categories of file are excluded from version control. The Syzygy tablebases amount to 33 MB of
generated data, and the training datasets to 15 GB of labelled positions; the repository holds the
code that produces and consumes both. Where the tablebases are absent, the engine searches such
endings instead of consulting them.

## Credit and licence

The harness, the baselines and the project scaffolding derive from the competition's
[starter kit](https://github.com/advitrocks9/aichessathon-starter) by Advit Arora, under the MIT
licence. The engine, the evaluation network, the training pipeline, the analysis tooling and the
tests are my own work. The project is MIT licensed; see [LICENSE](LICENSE).

Development was carried out with [Claude Code](https://claude.com/claude-code) as a pair programmer,
which accounts for the co-author trailers in the commit history.
