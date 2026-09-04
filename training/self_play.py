"""Generate self-play games so later steps can extract positions the agent actually
reaches, rather than only whatever a generic public dataset happened to cover. Dev-only
tooling -- writes to data/, never touches agent.py or engine/.

Usage: uv run python -m training.self_play --games 8 --prefix a
"""

import argparse
from pathlib import Path

from harness.referee import play_match
from harness.sandbox import local

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "selfplay_pgn"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--base-ms", type=int, default=10_000)
    parser.add_argument("--increment-ms", type=int, default=100)
    parser.add_argument("--prefix", default="g")
    arguments = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for i in range(arguments.games):
        outcome = play_match(local(ROOT), local(ROOT), arguments.base_ms, arguments.increment_ms)
        path = OUT_DIR / f"{arguments.prefix}_{i:03d}.pgn"
        path.write_text(outcome.pgn + "\n")
        print(
            f"{arguments.prefix} {i + 1}/{arguments.games}: "
            f"{outcome.result} by {outcome.termination}",
            flush=True,
        )


if __name__ == "__main__":
    main()
