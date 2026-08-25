"""Helpers to enforce execution inside the project-local .venv."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _venv_python(project_dir: Path) -> Path:
    """Interpreter for the project venv.

    ``OPEN_FINANCE_VENV`` points at a venv root kept outside the repo, so the
    environment does not have to live under a cloud-synced working tree. When
    it is unset the layout is the in-repo ``.venv``.
    """
    override = os.environ.get("OPEN_FINANCE_VENV")
    if override:
        return Path(override) / "Scripts" / "python.exe"
    return project_dir / ".venv" / "Scripts" / "python.exe"


def ensure_project_venv(script_file: str | Path, quiet: bool = False) -> None:
    """
    Re-exec the current script with project .venv Python if needed.

    Safe no-op when already inside the target venv.
    """
    if os.environ.get("OPEN_FINANCE_VENV_ENFORCED") == "1":
        return

    script_path = Path(script_file).resolve()
    if script_path.is_dir():
        candidate_dirs = [script_path]
    else:
        candidate_dirs = [script_path.parent, script_path.parent.parent]

    project_dir = None
    if not os.environ.get("OPEN_FINANCE_VENV"):
        for cand in candidate_dirs:
            if (cand / ".venv").exists():
                project_dir = cand
                break
    if project_dir is None:
        project_dir = script_path.parent if script_path.is_file() else script_path

    target_py = _venv_python(project_dir)

    if not target_py.exists():
        if not quiet:
            print(
                f"[VENV] WARNING: no project interpreter at {target_py}; running under "
                f"{sys.executable} instead. Set OPEN_FINANCE_VENV to the venv root.",
                file=sys.stderr,
            )
        return

    current = Path(sys.executable).resolve()
    target = target_py.resolve()
    if current == target:
        return

    env = os.environ.copy()
    env["OPEN_FINANCE_VENV_ENFORCED"] = "1"

    if not quiet:
        print(f"[VENV] Re-launching with project venv: {target}")

    cmd = [str(target), str(script_path), *sys.argv[1:]]
    result = subprocess.run(cmd, env=env)
    raise SystemExit(result.returncode)


def ensure_module(module: str, script_file: str | Path, quiet: bool = False) -> None:
    """Re-exec the script under an interpreter that CAN import ``module`` if the current one can't.

    Some scripts need packages that live in a different interpreter than the one on PATH
    (e.g. ``google.cloud.bigquery`` / ``tabulate`` are in the system Python, not a project
    ``.venv``). Rather than force the user to remember ``py -3.11``, this transparently relaunches
    the script with the first candidate interpreter that has the module. Safe no-op when the
    current interpreter already has it. Guarded against infinite relaunch loops.
    """
    try:
        __import__(module)
        return                                    # current interpreter already has it
    except Exception:
        pass
    if os.environ.get("OPEN_FINANCE_INTERP_REEXEC") == "1":
        return                                    # already relaunched once — let the real ImportError surface

    script_path = Path(script_file).resolve()
    candidates = [["py", "-3.11"], ["py", "-3"], ["python3.11"], ["python3"], ["python"]]
    for cand in candidates:
        try:
            chk = subprocess.run([*cand, "-c", f"import {module}"],
                                 capture_output=True, timeout=60)
        except Exception:
            continue
        if chk.returncode == 0:
            env = os.environ.copy()
            env["OPEN_FINANCE_INTERP_REEXEC"] = "1"
            if not quiet:
                print(f"[INTERP] '{module}' missing here; relaunching under: {' '.join(cand)}")
            result = subprocess.run([*cand, str(script_path), *sys.argv[1:]], env=env)
            raise SystemExit(result.returncode)
    # No suitable interpreter found — fall through; the script's own import will raise a clear error.
