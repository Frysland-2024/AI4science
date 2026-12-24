"""Build a self-contained, zero-install Windows portable bundle for PiezoAI v1.2.0.

Outputs to <_local/dist_portable>/PiezoAI_v1.2.0_portable/ and .zip (never tracked in Git).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

DEPLOY_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEPLOY_DIR.parents[1]

EMBED_PYTHON_ZIP = "python-3.11.9-embed-amd64.zip"
EMBED_PYTHON_URLS = (
    f"https://mirrors.huaweicloud.com/python/3.11.9/{EMBED_PYTHON_ZIP}",
    f"https://www.python.org/ftp/python/3.11.9/{EMBED_PYTHON_ZIP}",
)
CLI_PORTABLE_PACKAGES = ("onnxruntime", "numpy", "scipy")
GUI_PORTABLE_PACKAGES = ("PySide6-Essentials",)

CORE_FILES = (
    "piezoai_i18n.py",
    "piezoai_utils.py",
    "piezoai_predictor.py",
    "piezoai_physics.py",
    "piezoai_v12_modules.py",
    "piezoai_cli.py",
    "piezoai_gui.py",
    "pyproject.toml",
    "README_DEPLOY.md",
)
GUI_ASSET_FILES = ("icon.png",)
MODEL_FILES = (
    "model_bundle.json",
    "piezoai_backbone.onnx",
    "piezoai_five_class_head.npz",
)
FORBIDDEN_DATA_EXTS = {
    ".raw",
    ".ras",
    ".rasx",
    ".xy",
    ".xye",
    ".xrdml",
    ".brml",
    ".uxd",
    ".mdi",
    ".rd",
    ".xry",
    ".pt",
    ".pth",
    ".ckpt",
}
ABS_DRIVE_RE = re.compile(r"(?i)\b[cd-z]:[/\\]")


def _download_embed_python(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / EMBED_PYTHON_ZIP
    if target.is_file() and target.stat().st_size > 5_000_000:
        return target
    last_err: Exception | None = None
    for url in EMBED_PYTHON_URLS:
        try:
            tmp = target.with_suffix(".part")
            req = urllib.request.Request(url, headers={"User-Agent": "PiezoAI-PortableBuilder/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
                shutil.copyfileobj(resp, out)
            if tmp.stat().st_size < 5_000_000:
                raise RuntimeError(f"Downloaded zip unexpectedly small: {tmp.stat().st_size}")
            tmp.replace(target)
            return target
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download {EMBED_PYTHON_ZIP}: {last_err}")


def _prune_site_packages(site_packages: Path) -> None:
    for pattern in ("__pycache__", "tests", "test"):
        for d in sorted(site_packages.rglob(pattern), key=lambda p: len(p.parts), reverse=True):
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)
    for pyc in site_packages.rglob("*.pyc"):
        pyc.unlink(missing_ok=True)

    pyside_dir = site_packages / "PySide6"
    if pyside_dir.is_dir():
        for subdir in ("qml", "translations", "examples", "include", "typesystems", "metatypes", "glue", "scripts"):
            target = pyside_dir / subdir
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
        for ext in ("*.pyi", "*.lib"):
            for fp in pyside_dir.rglob(ext):
                fp.unlink(missing_ok=True)
        for exe_name in (
            "assistant.exe",
            "designer.exe",
            "linguist.exe",
            "lrelease.exe",
            "lupdate.exe",
            "qmllint.exe",
            "qmlformat.exe",
            "qmlls.exe",
            "rcc.exe",
            "uic.exe",
            "balsam.exe",
            "balsamui.exe",
            "qsb.exe",
            "svgtoqml.exe",
        ):
            exe_path = pyside_dir / exe_name
            if exe_path.is_file():
                exe_path.unlink(missing_ok=True)


def _dir_size_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def _audit_bundle_hygiene(bundle_dir: Path, *, include_gui: bool = True) -> None:
    for p in bundle_dir.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() in FORBIDDEN_DATA_EXTS:
            raise AssertionError(f"Forbidden file extension in portable bundle: {p}")
    check_paths = [
        *(bundle_dir / f for f in CORE_FILES if include_gui or f != "piezoai_gui.py"),
        bundle_dir / "models" / "model_bundle.json",
        bundle_dir / "PiezoAI_CLI.bat",
        bundle_dir / "DragDrop_PiezoAI.bat",
    ]
    if include_gui:
        check_paths.append(bundle_dir / "PiezoAI.bat")
    for check_file in check_paths:
        text = check_file.read_text(encoding="utf-8", errors="ignore")
        if ABS_DRIVE_RE.search(text):
            raise AssertionError(f"Hardcoded drive path found in {check_file.name}")


def _write_archive(bundle_dir: Path, zip_path: Path) -> None:
    tmp_zip = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(bundle_dir.rglob("*")):
            rel = file_path.relative_to(bundle_dir)
            if "__pycache__" in rel.parts or rel.suffix.lower() in {".pyc", ".pyo"}:
                continue
            if file_path.is_file():
                zf.write(file_path, arcname=(Path(bundle_dir.name) / rel).as_posix())
    tmp_zip.replace(zip_path)


def build_portable(
    output_dir: Path | None = None,
    *,
    skip_zip: bool = False,
    cli_only: bool = False,
    reuse_python_dir: Path | None = None,
) -> dict[str, object]:
    out_root = Path(output_dir).resolve() if output_dir else (REPO_ROOT / "_local" / "dist_portable")
    bundle_dir = out_root / "PiezoAI_v1.2.0_portable"
    zip_path = out_root / f"{bundle_dir.name}.zip"
    cache_dir = out_root / "_cache"

    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    py_dir = bundle_dir / "python"
    if reuse_python_dir is not None:
        shutil.copytree(Path(reuse_python_dir).resolve(), py_dir)
        _prune_site_packages(py_dir / "Lib" / "site-packages")
    else:
        embed_zip = _download_embed_python(cache_dir)
        py_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(embed_zip, "r") as zf:
            zf.extractall(py_dir)

        pth_files = sorted(py_dir.glob("python*._pth"))
        if not pth_files:
            raise FileNotFoundError(f"Missing python*._pth in {py_dir}")
        pth_files[0].write_text(
            "python311.zip\n.\n..\nLib\\site-packages\nimport site\n",
            encoding="utf-8",
        )

        site_packages = py_dir / "Lib" / "site-packages"
        site_packages.mkdir(parents=True, exist_ok=True)
        packages = CLI_PORTABLE_PACKAGES if cli_only else (*CLI_PORTABLE_PACKAGES, *GUI_PORTABLE_PACKAGES)
        subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--only-binary=:all:",
            "--platform",
            "win_amd64",
            "--python-version",
            "3.11",
            "--implementation",
            "cp",
            "--target",
            str(site_packages),
            "--no-compile",
            "--quiet",
            *packages,
        ],
        check=True,
    )
        _prune_site_packages(site_packages)

    for fname in CORE_FILES:
        if cli_only and fname == "piezoai_gui.py":
            continue
        shutil.copy2(DEPLOY_DIR / fname, bundle_dir / fname)
    if not cli_only:
        for fname in GUI_ASSET_FILES:
            src_asset = DEPLOY_DIR / fname
            if not src_asset.is_file():
                raise FileNotFoundError(f"Missing GUI asset for portable bundle: {src_asset}")
            shutil.copy2(src_asset, bundle_dir / fname)

    models_src = DEPLOY_DIR / "models"
    models_dst = bundle_dir / "models"
    models_dst.mkdir(parents=True, exist_ok=True)
    for fname in MODEL_FILES:
        src = models_src / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing model artifact for portable bundle: {src}")
        shutil.copy2(src, models_dst / fname)

    if not cli_only:
        (bundle_dir / "PiezoAI.bat").write_text(
            "@echo off\r\n"
            "setlocal\r\n"
            "set \"PYTHONUTF8=1\"\r\n"
            "set \"PIEZOAI_HOME=%~dp0\"\r\n"
            "start \"\" \"%PIEZOAI_HOME%python\\pythonw.exe\" \"%PIEZOAI_HOME%piezoai_gui.py\" %*\r\n"
            "exit /b 0\r\n",
            encoding="utf-8",
        )
    (bundle_dir / "PiezoAI_CLI.bat").write_text(
        "@echo off\r\n"
        "setlocal\r\n"
        "chcp 65001 >nul\r\n"
        "set \"PYTHONUTF8=1\"\r\n"
        "set \"PIEZOAI_HOME=%~dp0\"\r\n"
        "\"%PIEZOAI_HOME%python\\python.exe\" \"%PIEZOAI_HOME%piezoai_cli.py\" %*\r\n"
        "exit /b %ERRORLEVEL%\r\n",
        encoding="utf-8",
    )
    (bundle_dir / "DragDrop_PiezoAI.bat").write_text(
        "@echo off\r\n"
        "setlocal\r\n"
        "chcp 65001 >nul\r\n"
        "set \"PYTHONUTF8=1\"\r\n"
        "set \"PIEZOAI_HOME=%~dp0\"\r\n"
        "\"%PIEZOAI_HOME%python\\python.exe\" \"%PIEZOAI_HOME%piezoai_cli.py\" %*\r\n"
        "echo.\r\n"
        "pause\r\n",
        encoding="utf-8",
    )

    _audit_bundle_hygiene(bundle_dir, include_gui=not cli_only)

    # Verify embedded python launches and passes --verify-only cleanly
    proc = subprocess.run(
        [str(py_dir / "python.exe"), str(bundle_dir / "piezoai_cli.py"), "--verify-only"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    verify_payload = json.loads(proc.stdout)

    gui_verify_payload = None
    if not cli_only:
        env = os.environ.copy()
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["PYTHONUTF8"] = "1"
        gui_proc = subprocess.run(
            [str(py_dir / "python.exe"), str(bundle_dir / "piezoai_gui.py"), "--smoke-test"],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        gui_verify_payload = json.loads(gui_proc.stdout)

    # Include pure public synthetic demo examples after root hygiene audit
    examples_src = DEPLOY_DIR / "examples"
    if examples_src.is_dir():
        shutil.copytree(examples_src, bundle_dir / "examples", dirs_exist_ok=True)

    if not skip_zip:
        _write_archive(bundle_dir, zip_path)

    uncompressed_bytes = _dir_size_bytes(bundle_dir)
    zip_bytes = zip_path.stat().st_size if zip_path.is_file() else 0
    return {
        "bundle_dir": str(bundle_dir),
        "zip_path": str(zip_path) if not skip_zip else None,
        "include_gui": not cli_only,
        "uncompressed_bytes": uncompressed_bytes,
        "uncompressed_mb": round(uncompressed_bytes / (1024 * 1024), 2),
        "zip_bytes": zip_bytes,
        "zip_mb": round(zip_bytes / (1024 * 1024), 2),
        "models_bytes": _dir_size_bytes(models_dst),
        "python_runtime_bytes": _dir_size_bytes(py_dir),
        "verify": verify_payload,
        "gui_verify": gui_verify_payload,
        "zip_sha256": hashlib.sha256(zip_path.read_bytes()).hexdigest() if zip_path.is_file() else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None, help="Output root directory (default: _local/dist_portable)")
    parser.add_argument("--skip-zip", action="store_true", help="Skip creating .zip archive")
    parser.add_argument("--cli-only", action="store_true", help="Build CLI-only bundle without PySide6 GUI")
    parser.add_argument("--reuse-python-dir", type=Path, default=None, help="Optional existing clean embedded python runtime directory to reuse offline")
    args = parser.parse_args(argv)
    summary = build_portable(args.output_dir, skip_zip=args.skip_zip, cli_only=args.cli_only, reuse_python_dir=args.reuse_python_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
