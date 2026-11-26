"""Repo-local Weights & Biases setup.

This machine's global wandb login (``~/.netrc``) belongs to someone else, so this
repo never relies on it. Like a repo-local ``git config user.email``, credentials
come from ``<repo>/.env`` (gitignored) and override anything global:

    WANDB_API_KEY=...        # required for online logging
    WANDB_ENTITY=...         # your username or team
    WANDB_PROJECT=comp-vision-project

wandb gives ``WANDB_API_KEY`` precedence over ``~/.netrc``. If the key is missing
we refuse to start an online run instead of silently falling back to the global
login. Never run ``wandb login`` here: it overwrites the global ``~/.netrc``.
"""

import os
from typing import Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
DEFAULT_PROJECT = "comp-vision-project"


def load_repo_env(path: Optional[str] = None) -> dict:
    """Parse KEY=VALUE lines from the repo's .env into os.environ (overriding globals)."""
    path = path or os.path.join(REPO_ROOT, ".env")
    loaded = {}
    if not os.path.isfile(path):
        return loaded
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key.startswith("export "):
                key = key[len("export "):].strip()
            value = value.strip().strip('"').strip("'")
            os.environ[key] = value
            loaded[key] = value
    return loaded


def configure_env(env_path: Optional[str] = None) -> None:
    load_repo_env(env_path)
    os.environ.setdefault("WANDB_DIR", REPO_ROOT)  # runs -> <repo>/wandb/ (gitignored)
    os.environ.setdefault("WANDB_CONFIG_DIR", os.path.join(REPO_ROOT, ".wandb_config"))
    os.makedirs(os.environ["WANDB_CONFIG_DIR"], exist_ok=True)


def check_credentials() -> str:
    mode = os.environ.get("WANDB_MODE", "online").lower()
    if mode in ("online", "run") and not os.environ.get("WANDB_API_KEY"):
        raise SystemExit(
            "WANDB_API_KEY is not set for this repo. Copy .env.example to .env and add your key "
            "(https://wandb.ai/authorize). Refusing to fall back to the global ~/.netrc login. "
            "For a local-only run use WANDB_MODE=offline (or disabled)."
        )
    return mode


def init_run(job_type: str, config: dict, name: Optional[str] = None, group: Optional[str] = None, env_path=None):
    """Start a wandb run with the repo's credentials. Returns the run."""
    configure_env(env_path)
    check_credentials()
    import wandb  # imported after env is set so wandb reads the repo-local settings

    run = wandb.init(
        project=os.environ.get("WANDB_PROJECT", DEFAULT_PROJECT),
        entity=os.environ.get("WANDB_ENTITY") or None,
        job_type=job_type,
        name=name,
        group=group,
        config=config,
    )
    if not run.disabled:
        print(f"[wandb] logging to {run.entity}/{run.project} ({os.environ.get('WANDB_MODE', 'online')})")
    return run
