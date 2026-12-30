#!/usr/bin/env python3
"""Build the SoundFerry one-file executable (Windows .exe or Linux binary) with PyInstaller.

Typical usage:
    python build.py --clean
    python build.py --clean --debug
    python build.py --clean --install-deps
    python build.py --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST_DIR = ROOT / "dist"
BUILD_DIR = ROOT / "build" / "pyinstaller"
SPEC_DIR = BUILD_DIR / "spec"
WORK_DIR = BUILD_DIR / "work"
ENTRYPOINT = ROOT / "run.py"
APP_NAME = "SoundFerry"

DATA_DIRS = ("assets", "hotwords")
COLLECT_ALL_PACKAGES = (
    "espeakng_loader",
    "faster_whisper",
    # Chinese G2P for Kokoro v1.1-zh; jieba/pypinyin/cn2an load dictionaries from package data.
    "cn2an",
    "jieba",
    "kokoro_onnx",
    "misaki",
    "pypinyin",
    "pypinyin_dict",
    # Hy-MT2 local translation; bundled only when installed in the build env.
    "llama_cpp",
    "sherpa_onnx",
)
COLLECT_BINARY_PACKAGES = ("ctranslate2",)
COPY_METADATA_PACKAGES = ("faster-whisper", "kokoro-onnx", "llama-cpp-python")
HIDDEN_IMPORTS = (
    "dashscope.audio.asr",
    "dashscope.audio.tts_v2",
    "edge_tts",
    "google.protobuf",
    "pyaudio",
    "scipy.signal",
    "sentencepiece",
    "sounddevice",
    "soundfile",
    "tokenizers",
    "transformers.models.nllb.tokenization_nllb",
)
# pynput and keyring pick their backend at runtime, so PyInstaller cannot see it.
WINDOWS_HIDDEN_IMPORTS = (
    "keyring.backends.Windows",
    "pycaw.pycaw",
    "pynput.keyboard._win32",
    "pynput.mouse._win32",
    "uiautomation",
)
LINUX_HIDDEN_IMPORTS = (
    "keyring.backends.SecretService",
    "pynput.keyboard._xorg",
    "pynput.mouse._xorg",
    "pynput.keyboard._uinput",
)
EXCLUDED_MODULES = ("jax", "matplotlib", "tensorflow", "torch")


def run(command: list[str], *, env: dict[str, str] | None = None) -> None:
    print(">", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def _venv_python() -> Path:
    scripts = "Scripts" if os.name == "nt" else "bin"
    name = "python.exe" if os.name == "nt" else "python"
    return ROOT / ".venv" / scripts / name


def _is_windows() -> bool:
    return os.name == "nt"


def executable_path() -> Path:
    return DIST_DIR / (f"{APP_NAME}.exe" if _is_windows() else APP_NAME)


def hidden_imports() -> tuple[str, ...]:
    platform = WINDOWS_HIDDEN_IMPORTS if _is_windows() else LINUX_HIDDEN_IMPORTS
    return HIDDEN_IMPORTS + platform


def reexec_with_project_venv() -> None:
    """Always build with the project environment when it exists."""
    target = _venv_python()
    if not target.is_file():
        return
    try:
        already_using_venv = Path(sys.executable).resolve() == target.resolve()
    except OSError:
        return
    if already_using_venv or os.environ.get("SOUNDFERRY_BUILD_BOOTSTRAPPED") == "1":
        return
    env = os.environ.copy()
    env["SOUNDFERRY_BUILD_BOOTSTRAPPED"] = "1"
    argv = [str(target), str(Path(__file__).resolve()), *sys.argv[1:]]
    if _is_windows():
        # Windows execve spawns a new process and exits 0, hiding a failed build.
        raise SystemExit(subprocess.run(argv, env=env, check=False).returncode)
    os.execve(str(target), argv, env)


def module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def distribution_available(name: str) -> bool:
    try:
        importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def install_dependencies(*, hymt: bool = False) -> None:
    """Install the exact locked runtime and build dependencies."""
    lockfile = ROOT / "uv.lock"
    if not lockfile.is_file():
        raise RuntimeError("Missing uv.lock; run `uv lock` and commit it before building")
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError(
            "uv is required for reproducible builds. Install it from https://docs.astral.sh/uv/"
        )
    command = [uv, "sync", "--locked", "--group", "dev", "--active"]
    if hymt:
        command.extend(["--extra", "hymt"])
    run(command)


def require_hymt() -> None:
    """Check native libraries too, before removing any previous build."""
    try:
        run([sys.executable, "-c", "from llama_cpp import Llama"])
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("Hy-MT runtime unavailable; run uv sync --extra hymt") from exc


def validate_environment(*, allow_missing_pyinstaller: bool = False) -> None:
    if not (_is_windows() or sys.platform.startswith("linux")):
        raise RuntimeError("Builds run on Windows (SoundFerry.exe) or Linux (SoundFerry)")
    if not ENTRYPOINT.is_file():
        raise RuntimeError(f"Missing entry point: {ENTRYPOINT}")
    if not allow_missing_pyinstaller and not module_available("PyInstaller"):
        raise RuntimeError(
            "PyInstaller is not installed. Run build_exe.bat or "
            "python build.py --install-deps --clean"
        )


def clean_outputs() -> None:
    for path in (DIST_DIR, BUILD_DIR):
        if path.exists():
            print(f"Removing {path}")
            shutil.rmtree(path)


def _add_data(command: list[str], source: Path, destination: str) -> None:
    if source.exists():
        command.extend(["--add-data", f"{source}{os.pathsep}{destination}"])


def linux_input_method_binaries() -> list[tuple[Path, str]]:
    """Include the optional Fcitx5 Qt6 input-method plugin on Linux.

    PyQt6 wheels ship the IBus and compose plugins, but not the distro-provided
    Fcitx5 plugin. On Fcitx5 desktops ``QT_IM_MODULE=fcitx5`` would otherwise
    leave every packaged QLineEdit/QTextEdit unable to receive Chinese input.
    The plugin and its Qt6 DBus bridge are optional: builds on systems without
    Fcitx5 keep the normal PyQt6 input-context set unchanged.
    """
    if not sys.platform.startswith("linux"):
        return []
    plugin_candidates = [
        *Path("/usr/lib").glob(
            "*/qt6/plugins/platforminputcontexts/libfcitx5platforminputcontextplugin.so"
        ),
        Path("/usr/lib/qt6/plugins/platforminputcontexts/libfcitx5platforminputcontextplugin.so"),
    ]
    bridge_candidates = [
        *Path("/usr/lib").glob("*/libFcitx5Qt6DBusAddons.so.1"),
        Path("/usr/lib/libFcitx5Qt6DBusAddons.so.1"),
    ]
    plugin = next((path for path in plugin_candidates if path.is_file()), None)
    bridge = next((path for path in bridge_candidates if path.is_file()), None)
    if plugin is None or bridge is None:
        return []
    return [
        (plugin, "PyQt6/Qt6/plugins/platforminputcontexts"),
        (bridge, "."),
    ]


def msvc_runtime_dlls() -> list[Path]:
    """The VC++ runtime shipped inside the PyQt6 wheel.

    onnxruntime, ctranslate2 and sherpa-onnx need msvcp140.dll next to them; PyInstaller
    normally copies it from System32, but a Wine build only finds Wine's stand-ins there
    and skips them, leaving the exe to depend on an installed VC++ redistributable.
    """
    spec = importlib.util.find_spec("PyQt6")
    if spec is None or not spec.submodule_search_locations:
        return []
    qt_bin = Path(next(iter(spec.submodule_search_locations))) / "Qt6" / "bin"
    patterns = ("msvcp140*.dll", "vcruntime140*.dll", "concrt140.dll")
    return sorted({dll for pattern in patterns for dll in qt_bin.glob(pattern)})


def build_command(*, debug: bool, clean: bool) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--name",
        APP_NAME,
        "--onefile",
        "--console" if debug else "--windowed",
        "--distpath",
        str(DIST_DIR),
        "--workpath",
        str(WORK_DIR),
        "--specpath",
        str(SPEC_DIR),
        "--paths",
        str(ROOT),
    ]
    if clean:
        command.append("--clean")

    icon = ROOT / "assets" / "app_icon.ico"
    if _is_windows() and icon.is_file():
        command.extend(["--icon", str(icon)])
    if sys.platform.startswith("linux"):
        for source, destination in linux_input_method_binaries():
            command.extend(["--add-binary", f"{source}{os.pathsep}{destination}"])
    if _is_windows():
        helper = ROOT / "build" / "SoundFerryCapture.exe"
        if helper.is_file():
            command.extend(["--add-binary", f"{helper}{os.pathsep}."])
        for dll in msvc_runtime_dlls():
            command.extend(["--add-binary", f"{dll}{os.pathsep}."])

    for name in DATA_DIRS:
        _add_data(command, ROOT / name, name)

    # Bundle only the small VAD model. ASR/MT model caches can exceed 3 GB and
    # remain persistent outside the one-file extraction directory at runtime.
    vad_model = ROOT / "resource" / "vad" / "silero_vad.onnx"
    _add_data(command, vad_model, "resource/vad")

    command.extend(["--collect-submodules", "src"])
    command.extend(["--collect-submodules", "python_protogen"])
    for package in COLLECT_ALL_PACKAGES:
        if module_available(package):
            command.extend(["--collect-all", package])
    for package in COLLECT_BINARY_PACKAGES:
        if module_available(package):
            command.extend(["--collect-binaries", package])
    for distribution in COPY_METADATA_PACKAGES:
        # PyInstaller aborts the whole build on metadata of an uninstalled package.
        if distribution_available(distribution):
            command.extend(["--copy-metadata", distribution])
    for module in hidden_imports():
        if module_available(module.split(".", 1)[0]):
            command.extend(["--hidden-import", module])
    for module in EXCLUDED_MODULES:
        command.extend(["--exclude-module", module])

    command.append(str(ENTRYPOINT))
    return command


def write_checksum(executable: Path) -> Path:
    digest = hashlib.sha256()
    with executable.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    checksum = executable.with_suffix(executable.suffix + ".sha256")
    checksum.write_text(f"{digest.hexdigest()}  {executable.name}\n", encoding="ascii")
    return checksum


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the SoundFerry executable with PyInstaller")
    parser.add_argument(
        "--with-hymt", action="store_true", help="require the Hy-MT runtime (default on Linux)"
    )
    parser.add_argument("--clean", action="store_true", help="remove old build outputs first")
    parser.add_argument("--debug", action="store_true", help="keep a console window for logs")
    parser.add_argument(
        "--install-deps",
        action="store_true",
        help="sync the exact versions from uv.lock before building",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the PyInstaller command without changing files",
    )
    return parser.parse_args()


def main() -> int:
    reexec_with_project_venv()
    args = parse_args()
    hymt = args.with_hymt or sys.platform.startswith("linux")
    if args.install_deps and not args.dry_run:
        install_dependencies(hymt=hymt)
    if hymt and not args.dry_run:
        require_hymt()
    validate_environment(allow_missing_pyinstaller=args.dry_run)

    command = build_command(debug=args.debug, clean=args.clean)
    if args.dry_run:
        print(subprocess.list2cmdline(command))
        return 0

    if args.clean:
        clean_outputs()
    SPEC_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    run(command)

    executable = executable_path()
    if not executable.is_file():
        raise RuntimeError(f"PyInstaller completed but did not create {executable}")
    checksum = write_checksum(executable)
    size_mb = executable.stat().st_size / (1024 * 1024)
    print(f"\nBuild complete: {executable} ({size_mb:.1f} MB)")
    print(f"SHA-256:       {checksum}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
