"""Run the full demo pipeline: data -> fit -> evaluate -> policy comparison -> dashboard."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from adaptive_bkt.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["demo"] + sys.argv[1:]))
