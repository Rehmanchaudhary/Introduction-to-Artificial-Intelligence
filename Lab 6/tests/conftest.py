# conftest.py -- make the Lab 6 folder (parent of tests/) importable so
# `import main` works no matter where pytest is launched from.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
