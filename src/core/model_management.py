"""Explicit local ASR/MT preparation. No devices, configuration writes or cloud calls."""

from __future__ import annotations

import shutil
from pathlib import Path
from threading import Event

from src.engines.pipeline.llm_mt import HYMT_MODELS
from src.engines.pipeline.model_catalog import asr_language_problem, channel_asr_model
from src.engines.pipeline.model_sources import ModelSource, asr_source, hymt_source, nllb_source
from src.models.config import AppConfigModel
from src.models.enums import Direction
from src.utils import offline
from src.utils.file_integrity import matches_sha256
from src.utils.http_download import cancellable_download, check_cancelled
from src.utils.model_fetch import ReleaseManifest, model_write
from src.utils.resource_paths import model_resource_root


def local_directions(cfg: AppConfigModel) -> tuple[Direction, ...]:
    if (
        cfg.translation_mode != "economy"
        or cfg.economy_asr_backend != "local"
        or cfg.economy_mt_backend not in ("nllb", "hymt")
    ):
        raise ValueError("请选择本地识别和本地翻译")
    directions = []
    if cfg.enable_game:
        directions.append(Direction.INBOUND)
    if cfg.enable_mic and cfg.mic_mode != "direct":
        directions.append(Direction.OUTBOUND)
    if not directions:
        raise ValueError("没有启用翻译通道")
    for direction in directions:
        if problem := asr_language_problem(cfg, direction):
            raise ValueError(problem)
    return tuple(directions)


def selected_sources(cfg: AppConfigModel) -> tuple[ModelSource, ...]:
    if cfg.economy_mt_backend == "hymt" and not any(
        model.id == cfg.economy_hymt_model for model in HYMT_MODELS
    ):
        raise ValueError("未知的 Hy-MT 型号")
    models = dict.fromkeys(channel_asr_model(cfg, d) for d in local_directions(cfg))
    sources = [asr_source(model) for model in models]
    sources.append(
        hymt_source(cfg.economy_hymt_model)
        if cfg.economy_mt_backend == "hymt"
        else nllb_source(cfg.economy_nllb_model)
    )
    result = []
    for source in sources:
        if not source or not source.manifest:
            raise ValueError("没有该型号的文件清单")
        result.append(source)
    return tuple(result)


def _managed_files(source: ModelSource) -> list[Path]:
    """Only the pinned filenames and our own transfer artifacts, never an entire folder."""
    root = model_resource_root()
    if (
        root.is_symlink()
        or root.is_junction()
        or not source.manifest
        or not source.path.is_relative_to(root)
        or source.path == root
    ):
        raise ValueError("非受管模型目录")
    names = [item.path for item in source.manifest.files]
    if isinstance(source.manifest, ReleaseManifest):
        names.append("release.tar.bz2")
    paths = []
    for name in names:
        if not name or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("模型清单路径无效")
        for suffix in ("", ".part", ".sha256"):
            path = source.path / (name + suffix)
            if not path.is_relative_to(root) or ".." in path.parts:
                raise ValueError("非受管模型路径")
            current = root
            for part in path.relative_to(root).parts:
                current = current / part
                if current.is_symlink() or current.is_junction():
                    raise ValueError("模型路径包含链接，请手动检查")
            if path.exists() and (not path.is_file() or path.stat().st_nlink > 1):
                raise ValueError("模型路径不是独立文件")
            paths.append(path)
    return paths


def remove_model(source: ModelSource) -> int:
    with model_write(source.path, wait=False):
        files = _managed_files(source)
        removed = 0
        for path in files:
            if path.is_file():
                path.unlink()
                removed += 1
        return removed


def _required_download_bytes(sources: tuple[ModelSource, ...]) -> tuple[Path, int]:
    """Estimate additional peak bytes, accounting for verified files and resumable parts."""
    roots: dict[Path, int] = {}
    for source in sources:
        manifest = source.manifest
        if manifest is None:
            raise ValueError("没有文件清单")
        required = 0
        for item in manifest.files:
            path = source.path / item.path
            if (
                path.is_file()
                and path.stat().st_size == item.size
                and matches_sha256(path, item.sha256, cache=False)
            ):
                continue
            part = source.path / f"{item.path}.part"
            partial = part.stat().st_size if part.is_file() else 0
            required += item.size if partial > item.size else item.size - partial
        if isinstance(manifest, ReleaseManifest) and required:
            archive = source.path / "release.tar.bz2"
            archive_ready = (
                archive.is_file()
                and archive.stat().st_size == manifest.archive.size
                and matches_sha256(archive, manifest.archive.sha256, cache=False)
            )
            if not archive_ready:
                archive_part = archive.with_name(archive.name + ".part")
                partial_size = archive_part.stat().st_size if archive_part.is_file() else 0
                required += (
                    manifest.archive.size
                    if partial_size > manifest.archive.size
                    else manifest.archive.size - partial_size
                )
            # Extraction occurs in a staging directory before atomic publication.
            required += sum(item.size for item in manifest.files)
        roots[source.path] = roots.get(source.path, 0) + required
    if not roots:
        return Path.cwd(), 0
    # Model roots may share a filesystem; check each mount with its aggregate requirement.
    root = next(iter(roots))
    required = sum(roots.values())
    return root, required


def _check_disk_space(sources: tuple[ModelSource, ...]) -> None:
    root, required = _required_download_bytes(sources)
    if not required:
        return
    probe = root
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    available = shutil.disk_usage(probe).free
    reserve = 256 * 1024 * 1024
    if available < required + reserve:
        need_mib = (required + 1024**2 - 1) // 1024**2
        free_mib = available // 1024**2
        raise OSError(
            f"磁盘空间不足：预计需要约 {need_mib} MiB，当前可用 {free_mib} MiB（另留 256 MiB）"
        )


def download_models(sources: tuple[ModelSource, ...], cancel: Event) -> None:
    offline.require_online("模型下载")
    with cancellable_download(cancel):
        for source in sources:
            _managed_files(source)
        _check_disk_space(sources)
        for source in sources:
            check_cancelled()
            _managed_files(source)
            if not source.manifest:
                raise ValueError("没有文件清单")
            source.manifest.fetch(
                source.path, label=source.title, key=f"manual:{source.path}:{source.title}"
            )
