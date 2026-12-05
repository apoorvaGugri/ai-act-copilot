"""Make test modules importable from each other (test_app reuses test_agent's fakes)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
