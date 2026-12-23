"""Local ASR/MT choices. A profile is a shortcut, never a second saved setting."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

from src.engines.pipeline.model_catalog import SENSEVOICE, ZIPFORMER_EN
from src.engines.pipeline.model_sources import ModelSource, asr_source, hymt_source, nllb_source
from src.engines.pipeline.nllb_mt import DEFAULT_NLLB_MODEL
from src.utils.file_integrity import matches_sha256

QWEN = "qwen3-asr-0.6b"
HY2 = "hy-mt2-1.8b"
HY3 = "hy-mt3-1.8b"
_NAMES = {
    ZIPFORMER_EN: "Zipformer EN",
    SENSEVOICE: "SenseVoice",
    QWEN: "Qwen3-ASR 0.6B",
    DEFAULT_NLLB_MODEL: "NLLB 600M",
    HY2: "Hy-MT2 1.8B",
    HY3: "Hy-MT3 1.8B",
}


@dataclass(frozen=True)
class ProfileContext:
    game: str | None
    mic: str | None
    offline: bool
    llama: bool
    qwen: bool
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

    @property
    def models(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(x for x in (self.game, self.mic, self.translation) if x))

    @property
    def summary(self) -> str:
        return "  +  ".join(_NAMES[x] for x in self.models)

    def details(self, ctx: ProfileContext) -> str:
        lines = []
        if self.game:
            lines.append(f"游戏/视频：{_NAMES[self.game]}")
        if self.mic:
            lines.append(f"麦克风：{_NAMES[self.mic]}")
        lines.append(f"翻译：{_NAMES[self.translation]}")
        if self.translation == DEFAULT_NLLB_MODEL and self.title != "轻量":
            lines.append(
                "离线模式仅使用 NLLB。" if ctx.offline else "未安装 llama-cpp-python，使用 NLLB。"
            )
        lines.append("保存模型更改会停止运行中的通道。")
        return "\n".join(lines)

    @property
    def fields(self) -> dict[str, str]:
        hymt = self.translation in {HY2, HY3}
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
    common = ctx.device_problem
    if not languages:
        common = "未启用翻译通道"
    elif any(x not in {"zh", "en", "ja", "ko"} for x in languages):
        common = "不支持此语言"
    use_hy = ctx.llama and not ctx.offline
    # When both languages need ASR, sharing SenseVoice costs less than loading
    # a second English recognizer. Keep Zipformer for English-only capture.
    light_english = SENSEVOICE if any(lang != "en" for lang in languages) else ZIPFORMER_EN
    rows: list[LocalProfile] = []
    for title, english, mt in [
        ("轻量", light_english, DEFAULT_NLLB_MODEL),
        ("均衡", SENSEVOICE, HY2),
        ("质量优先", QWEN, HY3),
    ]:

        def pick(lang: str | None, en: str = english) -> str | None:
            if lang is None:
                return None
            return en if lang == "en" else SENSEVOICE

        translation = mt if use_hy else DEFAULT_NLLB_MODEL
        game, mic = pick(ctx.game), pick(ctx.mic)
        required = []
        if SENSEVOICE in (game, mic) or ZIPFORMER_EN in (game, mic):
            required.append("sherpa_onnx")
        if translation == DEFAULT_NLLB_MODEL:
            required.extend(("ctranslate2", "transformers", "sentencepiece"))
        problem = common or next(
            (f"缺少 {name}" for name in required if name in ctx.missing_modules), ""
        )
        uses_qwen = QWEN in (game, mic)
        if not problem and uses_qwen and not ctx.qwen:
            problem = "缺少 Qwen 依赖"
        # Conservative total-RAM floors for concurrent model residency, not speed estimates.
        floor = 12 if uses_qwen else (6 if translation != DEFAULT_NLLB_MODEL else 3)
        if not problem and ctx.ram_gib is not None and ctx.ram_gib < floor:
            problem = f"需 {floor} GiB 内存"
        row = LocalProfile(title, game, mic, translation, problem)
        if not problem:
            for prev in rows:
                if row.fields == prev.fields:
                    row = LocalProfile(title, row.game, row.mic, translation, f"同「{prev.title}」")
                    break
        rows.append(row)
    return tuple(rows)


def profile_source(model: str) -> ModelSource | None:
    if model == DEFAULT_NLLB_MODEL:
        return nllb_source(model)
    if model in (HY2, HY3):
        return hymt_source(model)
    return asr_source(model)


@dataclass(frozen=True)
class FileStatus:
    label: str
    blocked: bool


def inspect_profiles(profiles: tuple[LocalProfile, ...], offline: bool) -> tuple[FileStatus, ...]:
    """Worker only. Deduplicate shared files, avoid sidecar writes and network access."""

    @cache
    def missing(model: str) -> int:
        source = profile_source(model)
        if source is None or source.manifest is None:
            raise ValueError(model)
        size = 0
        for item in source.manifest.files:
            path = source.path / item.path
            if (
                not path.is_file()
                or path.stat().st_size != item.size
                or (offline and not matches_sha256(path, item.sha256, cache=False))
            ):
                # One bad file rules out the whole offline combination. Avoid
                # hashing other large weights when it is already unusable.
                if offline:
                    return item.size
                size += item.size
        return size

    statuses = []
    for row in profiles:
        if row.problem:
            statuses.append(FileStatus(row.problem, True))
            continue
        try:
            sizes = (missing(model) for model in row.models)
            size = int(any(sizes)) if offline else sum(sizes)
        except (OSError, ValueError):
            statuses.append(FileStatus("文件不可读", True))
            continue
        if offline:
            statuses.append(FileStatus("离线文件不全或损坏" if size else "文件已校验", bool(size)))
        else:
            label = f"待下载约 {max(1, round(size / 1_000_000))} MB" if size else "文件已存在"
            statuses.append(FileStatus(label, False))
    return tuple(statuses)
