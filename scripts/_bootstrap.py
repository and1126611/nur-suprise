"""pip install -e . 없이도 scripts/ 를 실행할 수 있도록 src 를 경로에 추가."""
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
