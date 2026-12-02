"""Sets up a clone of Ode to Joy for building the map (docs/BUILDING.md), in three steps:

  1. engine: the R.U.S.E. 2.0 Project (the git submodule RUSE-2.0-Project, pinned at ENGINE_COMMIT) checked out;
  2. patch:  our engine changes (patches/ruse20-engine-all.patch) applied to it, once (skipped when already applied);
  3. venv:   a Python virtual environment .venv with requirements.txt installed.

    py -3.12 tools\\setup.py               # all three
    py -3.12 tools\\setup.py --no-venv     # steps 1 and 2 only
    py -3.12 tools\\setup.py --check       # say what is done and what isn't; change nothing

tools\\setup.ps1 finds Python and runs this. Standard library only; the .venv is made with the Python that runs this
script (3.12, 64-bit). Never touches the game: the build only reads it, later.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "RUSE-2.0-Project"
ENGINE_URL = "https://github.com/sneadtristen6/R.U.S.E-2.0-Project.git"
ENGINE_COMMIT = "353690c7c9345f194ef354586270ea5f2ac3642c"   # main, 2026-11-06 (Versions 0.9.8.16 / 0.4.8.16)
PATCH = ROOT / "patches" / "ruse20-engine-all.patch"
VENV = ROOT / ".venv"
REQUIREMENTS = ROOT / "requirements.txt"
PY_MIN = (3, 11)                  # the engine's requires-python
PY_TESTED = (3, 12)


class SetupError(Exception):
    pass


def say(msg: str) -> None:
    print(msg, flush=True)


def git(*args: str, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    try:
        p = subprocess.run(["git", *args], cwd=str(cwd or ROOT), capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
    except FileNotFoundError:
        raise SetupError("git was not found: install Git for Windows (https://git-scm.com) and run this again")
    if check and p.returncode != 0:
        raise SetupError(f"git {' '.join(args)} failed:\n{(p.stderr or p.stdout).strip()}")
    return p


def engine_ready() -> bool:
    return (ENGINE / ".git").exists() and (ENGINE / "src" / "rusemod").is_dir()


def step_engine(check_only: bool) -> None:
    if not engine_ready():
        if check_only:
            say("engine: not checked out (RUSE-2.0-Project is empty)")
            return
        if (ROOT / ".gitmodules").is_file() and (ROOT / ".git").exists():
            say("engine: git submodule update --init RUSE-2.0-Project ...")
            git("submodule", "update", "--init", "RUSE-2.0-Project")
        else:                         # (a copy without git's records, e.g. a source download: clone it)
            if ENGINE.exists() and any(ENGINE.iterdir()):
                raise SetupError(f"{ENGINE} holds files but is no git checkout: move it away and run this again")
            say(f"engine: cloning {ENGINE_URL} ...")
            git("clone", "--no-checkout", ENGINE_URL, str(ENGINE))
            git("checkout", "--detach", ENGINE_COMMIT, cwd=ENGINE)
    if not engine_ready():
        raise SetupError("engine: RUSE-2.0-Project is still not checked out")
    head = git("rev-parse", "HEAD", cwd=ENGINE).stdout.strip()
    if head == ENGINE_COMMIT:
        say(f"engine: RUSE-2.0-Project at {head[:10]} (the pinned commit)")
    else:
        say(f"engine: WARNING: RUSE-2.0-Project is at {head[:10]}, the patch was made for {ENGINE_COMMIT[:10]}. "
            f"If the patch fails: git -C RUSE-2.0-Project checkout {ENGINE_COMMIT}")


def _patch_file() -> Path:
    """The patch with LF line ends, in a temporary file: a checkout with core.autocrlf=true may have given the .patch
    file CRLF ends, which the engine's own files (LF: its .gitattributes) don't have."""
    if not PATCH.is_file():
        raise SetupError(f"patch: {PATCH} is missing")
    data = PATCH.read_bytes().replace(b"\r\n", b"\n")
    fd, name = tempfile.mkstemp(prefix="ruse20-engine-", suffix=".patch")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return Path(name)


def step_patch(check_only: bool) -> None:
    if not engine_ready():
        say("patch: waits for the engine")
        return
    tmp = _patch_file()
    try:
        rev = git("apply", "--check", "--reverse", "--whitespace=nowarn", str(tmp), cwd=ENGINE, check=False)
        if rev.returncode == 0:
            say("patch: already applied (nothing to do)")
            return
        fwd = git("apply", "--check", "--whitespace=nowarn", str(tmp), cwd=ENGINE, check=False)
        if fwd.returncode != 0:
            raise SetupError(
                "patch: patches/ruse20-engine-all.patch neither applies nor is applied to RUSE-2.0-Project. The engine "
                "has other changes, or is not at the pinned commit. Look at `git -C RUSE-2.0-Project status`; to start "
                f"the engine over (this discards changes in it!): git -C RUSE-2.0-Project checkout -f {ENGINE_COMMIT} "
                "and git -C RUSE-2.0-Project clean -fd, then run this again.\n"
                f"git said: {(fwd.stderr or fwd.stdout).strip()[:2000]}")
        if check_only:
            say("patch: not applied yet (it applies cleanly)")
            return
        git("apply", "--whitespace=nowarn", str(tmp), cwd=ENGINE)
        if git("apply", "--check", "--reverse", "--whitespace=nowarn", str(tmp), cwd=ENGINE,
               check=False).returncode != 0:
            raise SetupError("patch: applied, but does not read back as applied")
        say("patch: applied to RUSE-2.0-Project")
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def step_venv(check_only: bool) -> None:
    if sys.version_info[:2] < PY_MIN:
        raise SetupError(f"venv: Python {sys.version.split()[0]} is too old: use Python 3.12 (py -3.12 tools\\setup.py)")
    if sys.version_info[:2] != PY_TESTED:
        say(f"venv: note: Python {sys.version.split()[0]}; the map was built with {PY_TESTED[0]}.{PY_TESTED[1]}")
    py = venv_python()
    if not py.is_file():
        if check_only:
            say("venv: .venv not made yet")
            return
        say(f"venv: making .venv with Python {sys.version.split()[0]} ...")
        subprocess.run([sys.executable, "-m", "venv", str(VENV)], check=True)
    if check_only:
        p = subprocess.run([str(py), "-c", "import numpy, scipy, PIL; print(numpy.__version__, scipy.__version__, "
                                           "PIL.__version__)"], capture_output=True, text=True)
        say("venv: numpy, scipy, pillow: " + (p.stdout.strip() if p.returncode == 0 else "not all installed"))
        return
    say("venv: installing requirements.txt ...")
    subprocess.run([str(py), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(REQUIREMENTS)],
                   check=True)
    say(f"venv: ready ({py})")


def main() -> int:
    ap = argparse.ArgumentParser(description="Set up a clone of Ode to Joy for building the map.")
    ap.add_argument("--check", action="store_true", help="only say what is done and what isn't; change nothing")
    ap.add_argument("--no-venv", action="store_true", help="leave the Python environment out")
    args = ap.parse_args()
    try:
        step_engine(args.check)
        step_patch(args.check)
        if not args.no_venv:
            step_venv(args.check)
    except SetupError as exc:
        say(f"ERROR: {exc}")
        return 1
    except subprocess.CalledProcessError as exc:
        say(f"ERROR: {' '.join(map(str, exc.cmd))} failed (exit {exc.returncode})")
        return 1
    if not args.check:
        say("Setup done. Next: tools\\build.ps1 (docs/BUILDING.md).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
