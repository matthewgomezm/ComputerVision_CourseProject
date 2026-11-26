import os

import pytest

from project import wandb_utils


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for k in list(os.environ):
        if k.startswith("WANDB_"):
            monkeypatch.delenv(k)
    # keep wandb state out of the repo during tests
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setenv("WANDB_CONFIG_DIR", str(tmp_path / "cfg"))


def test_env_file_overrides_global(monkeypatch, tmp_path):
    monkeypatch.setenv("WANDB_API_KEY", "global-friends-key")
    env = tmp_path / ".env"
    env.write_text('# comment\nWANDB_API_KEY="mine"\nexport WANDB_ENTITY=me\n\nWANDB_PROJECT=p\n')
    loaded = wandb_utils.load_repo_env(str(env))
    assert loaded == {"WANDB_API_KEY": "mine", "WANDB_ENTITY": "me", "WANDB_PROJECT": "p"}
    assert os.environ["WANDB_API_KEY"] == "mine"


def test_missing_env_file_is_noop(tmp_path):
    assert wandb_utils.load_repo_env(str(tmp_path / "nope")) == {}


def test_online_without_key_refuses():
    with pytest.raises(SystemExit, match="WANDB_API_KEY"):
        wandb_utils.check_credentials()


@pytest.mark.parametrize("mode", ["offline", "disabled"])
def test_offline_modes_need_no_key(monkeypatch, mode):
    monkeypatch.setenv("WANDB_MODE", mode)
    assert wandb_utils.check_credentials() == mode


def test_disabled_run_logs_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("WANDB_MODE", "disabled")
    run = wandb_utils.init_run("test", {"a": 1}, env_path=str(tmp_path / "none"))
    run.log({"x": 1})
    run.finish()
