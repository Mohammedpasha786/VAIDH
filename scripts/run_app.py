"""Launch the VAIDH Streamlit application."""
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def main() -> None:
    app_path = BASE_DIR / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path)]
    raise SystemExit(subprocess.call(cmd, cwd=str(BASE_DIR)))


if __name__ == "__main__":
    main()
