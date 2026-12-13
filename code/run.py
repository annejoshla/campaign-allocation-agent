from pathlib import Path

from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
ENV_PATH = REPO_ROOT / ".env"
if not ENV_PATH.is_file():
    ENV_PATH = CODE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=False)

from agent.run import main

if __name__ == "__main__":
    raise SystemExit(main())
