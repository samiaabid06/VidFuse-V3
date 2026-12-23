"""Deploy the backend to a free Hugging Face Space (Docker, CPU basic: 2 vCPU, 16 GB RAM).

Prerequisites (both free, no payment details):
  1. Log in once:          .venv\\Scripts\\hf.exe auth login      (a token with write access)
  2. Database address:     .env.production in the repository root (git-ignored) containing
                           DATABASE_URL=postgresql://...  (Supabase session pooler string)

Then, from the repository root:   .venv\\Scripts\\python.exe deploy/hf_deploy.py

Creates (if missing) the public Space <you>/vidfuse-api and the private dataset
<you>/vidfuse-storage that keeps uploads and results across Space restarts, sets the Space
secrets and variables, and uploads the backend. Secrets are never printed.
"""

import argparse
import secrets
import sys
from pathlib import Path

from huggingface_hub import HfApi, get_token

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_ORIGIN = "https://vid-fuse-v3.vercel.app"


def read_env_file(path: Path) -> dict:
    values = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", default="vidfuse-api")
    ap.add_argument("--storage", default="vidfuse-storage")
    ap.add_argument("--rotate-jwt", action="store_true", help="new JWT secret (logs everyone out)")
    args = ap.parse_args()

    token = get_token()
    if not token:
        print("Not logged in to Hugging Face. Run: .venv\\Scripts\\hf.exe auth login")
        return 1
    api = HfApi(token=token)
    user = api.whoami()["name"]
    space_id, storage_id = f"{user}/{args.space}", f"{user}/{args.storage}"

    env = read_env_file(ROOT / ".env.production")
    database_url = env.get("DATABASE_URL", "")
    if not database_url.startswith(("postgres://", "postgresql://", "postgresql+psycopg://")):
        print("Put DATABASE_URL=postgresql://... in .env.production (repository root).")
        return 1
    if "[YOUR-PASSWORD]" in database_url:
        print("Replace [YOUR-PASSWORD] in DATABASE_URL with your Supabase database password.")
        return 1

    api.create_repo(storage_id, repo_type="dataset", private=True, exist_ok=True)
    new_space = not api.repo_exists(space_id, repo_type="space")
    api.create_repo(space_id, repo_type="space", space_sdk="docker", private=False, exist_ok=True)

    api.add_space_secret(space_id, "DATABASE_URL", database_url)
    api.add_space_secret(space_id, "HF_TOKEN", token)
    if new_space or args.rotate_jwt:
        api.add_space_secret(space_id, "JWT_SECRET_KEY", secrets.token_urlsafe(64))
    for key, value in {
        "CORS_ORIGINS": FRONTEND_ORIGIN,
        "REMOTE_STORAGE_REPO": storage_id,
        "SUMMARY_BUDGET_RATIO": "0.15",
        "WHISPER_MODEL_SIZE": "base",
    }.items():
        api.add_space_variable(space_id, key, value)

    api.upload_file(path_or_fileobj=str(ROOT / "deploy" / "space" / "README.md"),
                    path_in_repo="README.md", repo_id=space_id, repo_type="space")
    api.upload_folder(
        folder_path=str(ROOT), repo_id=space_id, repo_type="space",
        allow_patterns=["Dockerfile", ".dockerignore", "requirements.txt", "requirements-ml.txt",
                        "backend/**", "deploy/**"],
        ignore_patterns=["**/__pycache__/**", "backend/tests/**", "**/*.pyc", "**/.pytest_cache/**",
                         "deploy/space/**", "*.backup"],
        commit_message="Deploy VidFuse backend",
    )
    host = f"https://{user}-{args.space}.hf.space".lower().replace("_", "-")
    print(f"Space:    https://huggingface.co/spaces/{space_id}")
    print(f"Backend:  {host}")
    print(f"Storage:  https://huggingface.co/datasets/{storage_id} (private)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
