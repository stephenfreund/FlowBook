"""The timings file survives concurrent writers (AUDIT_REPORT D7)."""
import json
import multiprocessing as mp
import sys

import pytest

from flowbook.util.output import _merge_timings_into_file

WRITERS = 8
ENTRIES = 200


@pytest.mark.skipif(sys.platform == "win32", reason="advisory file locking is POSIX-only")
def test_concurrent_merges_keep_valid_json_and_every_entry(tmp_path):
    path = str(tmp_path / "flowbook-times.json")
    ctx = mp.get_context("spawn")
    # Target the library function itself: spawned children cannot import this test module
    # under --import-mode=importlib.
    procs = [ctx.Process(target=_merge_timings_into_file,
                         args=(path, [{"key": f"w{w}", "duration": float(i)} for i in range(ENTRIES)]))
             for w in range(WRITERS)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    data = json.load(open(path))
    assert len(data) == WRITERS * ENTRIES
    assert {d["key"] for d in data} == {f"w{w}" for w in range(WRITERS)}


def test_merge_appends_to_existing_and_replaces_corrupt(tmp_path):
    path = tmp_path / "t.json"
    _merge_timings_into_file(str(path), [{"key": "a", "duration": 1.0}])
    _merge_timings_into_file(str(path), [{"key": "b", "duration": 2.0}])
    assert [d["key"] for d in json.load(open(path))] == ["a", "b"]
    path.write_text("[]garbage")
    _merge_timings_into_file(str(path), [{"key": "c", "duration": 3.0}])
    assert [d["key"] for d in json.load(open(path))] == ["c"]
