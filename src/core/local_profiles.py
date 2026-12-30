"""Local ASR/MT choices. A profile is a shortcut, never a second saved setting."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from functools import cache

from src.engines.pipeline.model_catalog import SENSEVOICE, ZIPFORMER_EN
from src.engines.pipeline.model_sources import ModelSource, asr_source, hymt_source, nllb_source
from src.engines.pipeline.nllb_mt import DEFAULT_NLLB_MODEL
from src.utils.file_integrity import matches_sha256

HY2 = "hy-mt2-1.8b"
_NAMES = {
    ZIPFORMER_EN: "Zipformer EN",
    SENSEVOICE: "SenseVoice",
    DEFAULT_NLLB_MODEL: "NLLB 600M",
    HY2: "Hy-MT2 1.8B",
}


@dataclass(frozen=True)
class ProfileContext:
    game: str | None
    mic: str | None
    offline: bool
    llama: bool
    ram_gib: float | None
    device_problem: str = ""
    missing_modules: frozenset[str] = frozenset()


@dataclass(frozen=True)
class LocalProfile:
    title: str
    game: str | None
    mic: str | None
    translation: str
    problem: str = ""
    recommendation: str = ""

    @property
    def models(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(x for x in (self.game, self.mic, self.translation) if x))

    @property
    def summary(self) -> str:
        return "  +  ".join(_NAMES[x] for x in self.models)

    def details(self) -> str:
        lines = []
        if self.game:
            lines.append(f"游戏/视频：{_NAMES[self.game]}")
        if self.mic:
            lines.append(f"麦克风：{_NAMES[self.mic]}")
        lines.append(f"翻译：{_NAMES[self.translation]}")
        if self.recommendation:
            lines.append(self.recommendation)
        lines.append("保存模型更改会停止运行中的通道。")
        return "\n".join(lines)

    @property
    def fields(self) -> dict[str, str]:
        hymt = self.translation == HY2
        values = {
            "translation_mode": "economy",
            "economy_asr_backend": "local",
            "economy_mt_backend": "hymt" if hymt else "nllb",
            "economy_hymt_model" if hymt else "economy_nllb_model": self.translation,
        }
        if self.game:
            values["economy_asr_game_model"] = self.game
        if self.mic:
            values["economy_asr_mic_model"] = self.mic
        return values


def local_profiles(ctx: ProfileContext) -> tuple[LocalProfile, ...]:
    """Resolve against input languages, including the reversed language pair."""
    languages = [x for x in (ctx.game, ctx.mic) if x is not None]
    if not languages:
        return ()
    common = ctx.device_problem
    if any(x not in {"zh", "en", "ja", "ko"} for x in languages):
        common = "不支持此语言"

    # These are use cases, not quality tiers. Omit inapplicable choices instead
    # of falling back to another row's models or changing a saved selection.
    options = [("日常字幕", SENSEVOICE, DEFAULT_NLLB_MODEL)]
    if "en" in languages:
        options.append(("英语短词", ZIPFORMER_EN, DEFAULT_NLLB_MODEL))
    if ctx.llama:
        options.append(("Hy-MT2", SENSEVOICE, HY2))

    def pick(lang: str | None, english: str) -> str | None:
        if lang is None:
            return None
        return english if lang == "en" else SENSEVOICE

    rows: list[LocalProfile] = []
    for title, english, translation in options:
        required = ["sherpa_onnx"]
        if translation == DEFAULT_NLLB_MODEL:
            required.extend(("ctranslate2", "transformers", "sentencepiece"))
        problem = common or next(
            (f"缺少 {name}" for name in required if name in ctx.missing_modules), ""
        )
        floor = 6 if translation == HY2 else 3
        recommendation = (
            f"建议至少 {floor} GiB 内存；这是并发驻留建议，不是速度保证。"
            if ctx.ram_gib is not None and ctx.ram_gib < floor
            else ""
        )
        rows.append(
            LocalProfile(
                title,
                pick(ctx.game, english),
                pick(ctx.mic, english),
                translation,
                problem,
                recommendation,
            )
        )
    return tuple(rows)


def profile_source(model: str) -> ModelSource | None:
    if model == DEFAULT_NLLB_MODEL:
        return nllb_source(model)
    if model == HY2:
        return hymt_source(model)
    return asr_source(model)


@dataclass(frozen=True)
class FileStatus:
    label: str
    blocked: bool
    state: str = "unavailable"


def inspect_profiles(profiles: tuple[LocalProfile, ...], offline: bool) -> tuple[FileStatus, ...]:
    """Worker only. Deduplicate shared files, avoid sidecar writes and network access."""

    @cache
    def runtime_problem(module: str, symbol: str, label: str) -> str:
        # The Python wrapper can be discoverable even if its native runtime is missing.
        # Check once per inspection, on the same worker as the file checks.
        try:
            if not callable(getattr(importlib.import_module(module), symbol)):
                return f"{label} 运行库加载失败"
        except (ImportError, OSError, AttributeError, RuntimeError):
            return f"{label} 运行库加载失败"
        return ""

    @cache
    def inspect_model(model: str) -> tuple[int, bool]:
        source = profile_source(model)
        if source is None or source.manifest is None:
            raise ValueError(model)
        missing_size = 0
        invalid = False
        for item in source.manifest.files:
            path = source.path / item.path
            if not path.is_file():
                missing_size += item.size
                continue
            if path.stat().st_size != item.size:
                missing_size += item.size
                invalid = True
                continue
            # File existence and matching size do not prove that a model can load.
            if not matches_sha256(path, item.sha256, cache=False):
                missing_size += item.size
                invalid = True
        return missing_size, invalid

    statuses = []
    for row in profiles:
        problem = row.problem
        if not problem and (SENSEVOICE in row.models or ZIPFORMER_EN in row.models):
            problem = runtime_problem("sherpa_onnx", "OfflineRecognizer", "Sherpa")
        if not problem and row.translation == HY2:
            problem = runtime_problem("llama_cpp", "Llama", "llama.cpp")
        if problem:
            statuses.append(FileStatus(problem, True))
            continue
        try:
            states = tuple(inspect_model(model) for model in row.models)
            size = sum(missing_size for missing_size, _invalid in states)
            invalid = any(is_invalid for _missing_size, is_invalid in states)
        except (OSError, ValueError):
            statuses.append(FileStatus("文件不可读", True))
            continue
        if not size:
            statuses.append(FileStatus("文件已校验", False, "verified"))
        elif offline:
            statuses.append(FileStatus("离线文件不全或损坏", True, "invalid"))
        else:
            amount = f"约 {max(1, round(size / 1_000_000))} MB"
            label = f"待修复 {amount}" if invalid else f"待下载 {amount}"
            statuses.append(FileStatus(label, False, "invalid" if invalid else "missing"))
    return tuple(statuses)
