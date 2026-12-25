"""UB-31: the shell entry points must bootstrap before they import.

Two defects, both observed from a real ``./run.sh`` invocation:

1. **Ordering.** ``run.sh``/``run.bat`` ran STEP 0 (data extraction) *before*
   STEP 1 (environment setup). ``codes.extract_data`` reaches
   ``codes.generate_boxes_polygons``, which imports ``pandas`` at module level,
   but ``pandas`` is only installed by ``codes.setup``. Any environment that is
   not already provisioned therefore dies with ``ModuleNotFoundError`` before
   setup ever runs. ``SetupManager.run()`` already orders this correctly
   (install at its step 4, extract at its step 7).

2. **venv lifecycle.** ``run.sh`` ran ``uv venv`` unconditionally against an
   existing ``.venv`` (interactive: prompts and *replaces*, destroying every
   installed dependency; non-interactive: hard-errors, and ``set -e`` aborts
   the script), then created a *second* venv over the top with stdlib
   ``python -m venv`` — contradicting the uv-only flow of CLAUDE.md §3.1.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RUN_SH = PROJECT_ROOT / "run.sh"
RUN_BAT = PROJECT_ROOT / "run.bat"


def _code_only(text: str) -> str:
    """Strip comment lines so prose about a defect cannot satisfy a test."""
    lines = []
    for ln in text.splitlines():
        stripped = ln.strip()
        if stripped.startswith("#") or stripped.upper().startswith("REM "):
            continue
        lines.append(ln)
    return "\n".join(lines)


def _positions(text: str, *patterns: str) -> list[int]:
    """Return the offset of the first match of each pattern (-1 if absent)."""
    out = []
    for pat in patterns:
        m = re.search(pat, text, re.MULTILINE)
        out.append(m.start() if m else -1)
    return out


# --------------------------------------------------------------------------
# 1. Ordering: setup (installs deps) must precede extraction (imports them)
# --------------------------------------------------------------------------

def test_run_sh_runs_setup_before_extraction():
    text = _code_only(RUN_SH.read_text())
    body = text[text.index("main() {"):]
    setup_at, extract_at = _positions(body, r"^\s*run_setup$", r"^\s*run_extract$")
    assert setup_at != -1 and extract_at != -1, "both stages must be invoked"
    assert setup_at < extract_at, (
        "run.sh invokes extraction before setup: extract_data imports pandas, "
        "which only codes.setup installs (ModuleNotFoundError on a fresh venv)"
    )


def test_run_bat_runs_setup_before_extraction():
    text = _code_only(RUN_BAT.read_text())
    setup_at, extract_at = _positions(
        text, r"-m codes\.setup", r"-m codes\.extract_data"
    )
    assert setup_at != -1 and extract_at != -1
    assert setup_at < extract_at, "run.bat shares run.sh's misordered bootstrap"


# --------------------------------------------------------------------------
# 2. venv lifecycle
# --------------------------------------------------------------------------

def test_run_sh_creates_exactly_one_venv():
    """No stdlib ``python -m venv`` on top of the uv-created environment."""
    text = _code_only(RUN_SH.read_text())
    assert not re.search(r"-m\s+venv\b", text), (
        "run.sh creates a second venv with stdlib venv over the uv one; it "
        "re-stamps pyvenv.cfg and contradicts the uv-only flow (CLAUDE.md §3.1)"
    )


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv not on PATH")
def test_venv_bootstrap_preserves_an_existing_environment(tmp_path):
    """Execute run.sh's real venv-creation line twice; deps must survive.

    Behavioural, not textual: the first call creates the environment, a marker
    file stands in for an installed dependency, and the second call must exit 0
    *without* a prompt and *without* removing the marker.
    """
    line = next(
        ln.strip()
        for ln in RUN_SH.read_text().splitlines()
        if ln.strip().startswith("uv venv")
    )

    def invoke():
        return subprocess.run(
            ["bash", "-c", line],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,   # non-interactive: no prompt may block
            timeout=180,
        )

    first = invoke()
    assert first.returncode == 0, f"initial venv creation failed:\n{first.stderr}"

    site = next(tmp_path.glob(".venv/lib/python*/site-packages"))
    marker = site / "installed_dependency_marker.py"
    marker.write_text("# stands in for pandas\n")

    second = invoke()
    assert second.returncode == 0, (
        "re-running run.sh's venv step fails on an existing .venv; with "
        f"`set -e` that aborts the script:\n{second.stderr}"
    )
    assert marker.exists(), (
        "re-running run.sh's venv step destroyed the existing environment — "
        "this is what removed pandas from a working install"
    )


# --------------------------------------------------------------------------
# 3. The preflight gate must check the installer that is actually used
# --------------------------------------------------------------------------
# `uv pip sync` (the installer since T3.5/UB-20b) enforces the lockfile
# exactly, so it *uninstalls* pip and setuptools — neither is in the lock.
# Gating setup on pip therefore made the SECOND `./run.sh` fail on the very
# venv the first one had just provisioned correctly. The old script masked
# this by recreating the venv with stdlib `python -m venv` every run, which
# re-added pip — the same line that destroyed installed dependencies.

def _setup_module():
    import codes.setup as setup_mod
    return setup_mod


def _patch_tools(monkeypatch, *, pip: bool, uv: bool):
    """Force the presence/absence of pip and uv for the preflight gate."""
    setup_mod = _setup_module()
    real_run = subprocess.run

    def fake_run(cmd, *args, **kwargs):
        argv = list(cmd)
        if not pip and argv[1:3] == ["-m", "pip"]:
            raise subprocess.CalledProcessError(1, argv)
        if not uv and argv[:1] == ["uv"]:
            raise FileNotFoundError("uv")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(setup_mod.subprocess, "run", fake_run)
    return setup_mod


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv not on PATH")
def test_preflight_passes_in_a_uv_venv_without_pip(monkeypatch):
    setup_mod = _patch_tools(monkeypatch, pip=False, uv=True)
    mgr = setup_mod.SetupManager()
    assert mgr.check_installer() is True, (
        "setup refuses to run in a uv-provisioned venv that has no pip — "
        "exactly the state `uv pip sync` leaves behind, so ./run.sh could "
        "never be run twice"
    )


def test_preflight_fails_without_uv(monkeypatch):
    """R4: the tool that *is* required must still be a hard gate."""
    setup_mod = _patch_tools(monkeypatch, pip=True, uv=False)
    mgr = setup_mod.SetupManager()
    assert mgr.check_installer() is False


# --------------------------------------------------------------------------
# 4. `--resume <id>` must own the shell's run id too
# --------------------------------------------------------------------------
# Python's precedence is --resume > UBENCH_RUN_ID > fresh timestamp. run.sh
# minted its own timestamp unconditionally, so `./run.sh --resume <id>` wrote
# console.log/setup.log/extract.log into a *fresh* orphan `logs/<ts>` dir while
# Python wrote the run's real artifacts into `logs/<id>` — and the closing
# "Full console log:" line pointed at the empty dir. Same one-run-one-identity
# contract as UB-14, which fixed only the non-resume case.

def _shell_function(name: str, text: str) -> str:
    """Extract a shell function body so it can be executed in isolation."""
    start = text.index(f"{name}() {{")
    end = text.index("\n}\n", start) + len("\n}\n")
    return text[start:end]


def _run_id(*args: str, exported: str | None = None) -> str:
    fn = _shell_function("resolve_run_id", RUN_SH.read_text())
    script = fn + '\nresolve_run_id "$@"\n'
    env = {k: v for k, v in os.environ.items() if k != "UBENCH_RUN_ID"}
    if exported is not None:
        env["UBENCH_RUN_ID"] = exported
    out = subprocess.run(
        ["bash", "-c", script, "bash", *args],
        capture_output=True, text=True, timeout=30, env=env,
    )
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def test_resume_id_becomes_the_shell_run_id():
    assert _run_id("--resume", "2026-08-30_00-07-15") == "2026-08-30_00-07-15"


def test_resume_equals_form_is_honoured():
    assert _run_id("--resume=2026-08-30_00-07-15") == "2026-08-30_00-07-15"


def test_resume_id_survives_other_flags():
    got = _run_id("--models", "unet", "--resume", "my-run", "--skip-benchmark")
    assert got == "my-run"


def test_without_resume_a_fresh_timestamp_is_minted():
    got = _run_id("--models", "unet")
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}", got), got


# UB-41: the middle step of that precedence. run.sh overwrote an exported
# UBENCH_RUN_ID with a timestamp, so the documented
# `export UBENCH_RUN_ID=corrected-1; ./run.sh` could not later be continued
# with `--resume corrected-1`.

def test_exported_run_id_is_honoured():
    assert _run_id("--models", "unet", exported="corrected-1") == "corrected-1"


def test_resume_wins_over_an_exported_run_id():
    assert _run_id("--resume", "my-run", exported="other") == "my-run"


def test_empty_exported_run_id_counts_as_unset():
    got = _run_id("--models", "unet", exported="")
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}", got), got
