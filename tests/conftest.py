import sys
from pathlib import Path

# make the project packages (detectors, evaluation, ...) importable from the tests
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
