"""Run a command target the way bin/crova-video does: a module name, or a path to a .py file.

Used by the wrappers that run another target in the same process (checks.miopen_mode, checks.cudnn_mode,
checks.teacher_force). Standard library only, so a wrapper can call it before torch is imported.
"""
import os
import runpy
import sys


def run_target(target: str, args: list[str]) -> None:
    """Run TARGET as __main__ with sys.argv = [TARGET, *args]."""
    sys.argv = [target, *args]
    if target.endswith(".py"):
        sys.path.insert(0, os.path.dirname(os.path.abspath(target)))
        runpy.run_path(target, run_name="__main__")
    else:
        runpy.run_module(target, run_name="__main__", alter_sys=True)
