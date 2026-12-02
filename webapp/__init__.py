"""Local operator interface. Algorithms remain in common/, scripts/ and z/."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / 'scripts', ROOT / 'z'):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
