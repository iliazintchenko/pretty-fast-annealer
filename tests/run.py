"""Run the test scripts one at a time against this checkout and list the failures.
python tests/run.py [name ...] runs tests/test_<name>.py for each name given, or every tests/test_*.py, each in its
own interpreter with the repository root on PYTHONPATH and a CPU-time cap of --cap seconds (default 300). A script
fails when it exits nonzero or reaches the cap. The exit status is the number of failures (capped at 100)."""
import argparse
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

tests = Path(__file__).resolve().parent
root = tests.parent
parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("names", nargs="*")
parser.add_argument("--cap", type=int, default=300)
args = parser.parse_args()
scripts = [tests / f"test_{name}.py" for name in args.names] or sorted(tests.glob("test_*.py"))
env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")])))


def capped():
    resource.setrlimit(resource.RLIMIT_CPU, (args.cap, args.cap))


failed = []
for script in scripts:
    t = time.time()
    done = subprocess.run([sys.executable, str(script)], cwd=root, env=env, preexec_fn=capped,
                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    status = "ok" if done.returncode == 0 else f"FAILED ({done.returncode})"
    print(f"{script.name:<48} {status:<14} {time.time() - t:7.1f} s", flush=True)
    if done.returncode:
        failed.append(script.name)
        print("".join(done.stderr.splitlines(keepends=True)[-5:]), end="", flush=True)
print(f"{len(scripts) - len(failed)} of {len(scripts)} passed" + (": failed " + " ".join(failed) if failed else ""))
sys.exit(min(len(failed), 100))
