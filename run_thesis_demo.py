from __future__ import annotations

import os
import sys


def main() -> None:
    # Ensure `src/` is on sys.path for running without installation.
    repo_root = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.join(repo_root, "src")
    sys.path.insert(0, src_dir)

    from uav_thesis.main import main as run_main

    run_main()


if __name__ == "__main__":
    main()

