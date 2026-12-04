import sys
from pathlib import Path

# report.py sits one level up; the case is a script folder, not a package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
