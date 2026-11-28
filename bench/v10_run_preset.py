#!/usr/bin/env python3
"""Apply the same isolated preset to operator checks and diagnostic workers."""
import argparse
import os
from pathlib import Path
from v10_harness_common import preset_environment, isolated_environment

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--preset", choices=("v1", "v8", "v9", "v10"), required=True)
parser.add_argument("command", nargs=argparse.REMAINDER)
args = parser.parse_args()
command = args.command[1:] if args.command and args.command[0] == "--" else args.command
if not command:
    parser.error("a command is required after --")
env = dict(os.environ)
env.update(preset_environment(args.preset, env))
isolated_environment(env, ROOT / "runtime/v10_preset_checks")
env["PYTHONPATH"] = str(ROOT / "src") + ":" + str(ROOT / "runtime/applio") + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
os.execvpe(command[0], command, env)
