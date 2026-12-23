"""Local model storage and file checks, shared by onboarding and advanced settings."""

from __future__ import annotations

import tempfile
import threading
from pathlib import Path

from src.models.config import AppConfigModel
from src.models.enums import Direction


def check_model_dir(value: str) -> None:
    if not value:
        return
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"模型目录请填写完整路径：{value}")
    try:
        path.mkdir(parents=True, exist_ok=True)
        # Do not overwrite a similarly named user file when probing write access.
        with tempfile.NamedTemporaryFile(dir=path, prefix=".soundferry-write-"):
            pass
    except OSError as exc:
        raise ValueError(f"模型目录无法写入：{path}（{exc}）") from exc


def apply_model_storage(config: AppConfigModel) -> None:
    from src.utils.model_fetch import set_mirror_preference
    from src.utils.resource_paths import set_model_dir

    set_model_dir(config.model_dir)
    set_mirror_preference(config.model_mirror)


def check_setup_files(cfg: AppConfigModel, cancel: threading.Event) -> str:
    from src.engines.pipeline.offline_resources import check_channel

    if not cancel.is_set():
        check_channel(cfg, Direction.INBOUND, False)
    if cfg.enable_mic and not cancel.is_set():
        check_channel(cfg, Direction.OUTBOUND, True)
    if cancel.is_set():
        return "已取消校验。"
    return "所选通道的离线模型文件校验通过，未启动模型。"
