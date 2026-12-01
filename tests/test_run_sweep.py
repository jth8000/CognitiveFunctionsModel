"""The sweep's stall watchdog: a silent run is stack-dumped, killed and reported; normal runs pass through."""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from run_sweep import STALLED, run_watched  # noqa: E402

HUNG = """
import faulthandler, signal
faulthandler.register(signal.SIGUSR1, all_threads=True)
print("started", flush=True)
def spin_forever():
    while True:
        pass
spin_forever()
"""


def test_stalled_run_is_dumped_and_killed(tmp_path):
    log = tmp_path / "run.log"
    rc = run_watched([sys.executable, "-c", HUNG], log, dict(os.environ), stall_seconds=2, poll=0.5)
    assert rc == STALLED
    text = log.read_text()
    assert "started" in text and "spin_forever" in text  # the stack dump names the stuck function


def test_normal_runs_pass_through(tmp_path):
    log = tmp_path / "run.log"
    assert run_watched([sys.executable, "-c", "print('hi')"], log, dict(os.environ), poll=0.5) == 0
    assert run_watched([sys.executable, "-c", "raise SystemExit(3)"], log, dict(os.environ), append=True, poll=0.5) == 3
    assert "hi" in log.read_text()  # append kept the first attempt's output


def test_keep_awake_holds_a_sleep_lock_only_inside():
    import shutil
    import subprocess

    import pytest

    from run_sweep import keep_awake

    if not shutil.which("systemd-inhibit"):
        pytest.skip("no systemd-inhibit")

    def locked(want: bool) -> bool:  # the lock takes a few ms to register, so poll for up to 5 s
        for _ in range(50):
            out = subprocess.run(["systemd-inhibit", "--list", "--no-pager"], capture_output=True, text=True).stdout
            if ("cfm-test-lock" in out) == want:
                return want
            time.sleep(0.1)
        return not want

    with keep_awake("cfm-test-lock") as proc:
        assert proc is not None and locked(True)
    assert not locked(False) and proc.returncode is not None  # released, and the helper exited
    with keep_awake("cfm-test-lock", enabled=False) as proc:
        assert proc is None and not locked(False)
