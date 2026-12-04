"""Wait for free disk space before a step that may push the system into swap.

On a 32 GB machine, every reload of a 17 GB model presses other programs' memory into swap
files on the boot disk; with little free space the disk can fill up. Long queues call
wait_for_free_disk before loading the next model, so swap has room to shrink first.
"""

from __future__ import annotations

import shutil
import time
from typing import Callable


def wait_for_free_disk(min_gb: float, path: str = "/", poll: float = 10.0, log: Callable[[str], None] = print, sleep=time.sleep) -> float:
    """Return the seconds waited until `path` has at least `min_gb` GB free (0 = no wait)."""
    waited = 0.0
    warned = False
    while True:
        free = shutil.disk_usage(path).free / 1e9
        if free >= min_gb:
            if warned:
                log(f"disk: {free:.1f} GB free after {waited:.0f} s, going on")
            return waited
        if not warned:
            log(f"disk: {free:.1f} GB free, waiting for {min_gb:.1f} GB before loading the model")
            warned = True
        sleep(poll)
        waited += poll
