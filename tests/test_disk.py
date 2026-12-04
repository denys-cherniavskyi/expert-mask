from collections import namedtuple

from expert_mask import disk

Usage = namedtuple("Usage", "total used free")


def test_waits_until_enough_space_then_reports_once(monkeypatch):
    free = iter([1e9, 2e9, 4e9])
    monkeypatch.setattr(disk.shutil, "disk_usage", lambda path: Usage(0, 0, next(free)))
    lines = []
    waited = disk.wait_for_free_disk(3.5, poll=10, log=lines.append, sleep=lambda s: None)
    assert waited == 20
    assert len(lines) == 2 and "waiting for 3.5 GB" in lines[0] and "going on" in lines[1]


def test_no_wait_and_no_log_when_space_is_there(monkeypatch):
    monkeypatch.setattr(disk.shutil, "disk_usage", lambda path: Usage(0, 0, 5e9))
    lines = []
    assert disk.wait_for_free_disk(3.5, log=lines.append, sleep=lambda s: None) == 0
    assert lines == []
