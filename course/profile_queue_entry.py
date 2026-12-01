"""Continue a running course driver under the account-wide GPU admission order."""

import fcntl
import os
import subprocess
import sys
from pathlib import Path

source = Path(__file__).resolve().parent
configured_root = os.environ.get("PROJECT_ROOT")
root = (
    Path(configured_root).resolve()
    if configured_root
    else Path(
        subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"], cwd=source.parent, text=True
        ).strip()
    )
)
# The original driver passes FD 8 into each process. Drop that inherited lock
# before acquiring the account lock, then reacquire the course lock inside it.
if os.path.exists("/proc/self/fd/8") and os.path.samefile(
    "/proc/self/fd/8", root / ".course/gpu.lock"
):
    fcntl.flock(8, fcntl.LOCK_UN)
os.execvp(
    "bash",
    [
        "bash",
        str(source.parent / "with_course_gpu.sh"),
        sys.executable,
        str(source / "inference_payload.py"),
        *sys.argv[1:],
    ],
)
