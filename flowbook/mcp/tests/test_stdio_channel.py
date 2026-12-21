"""Over the stdio transport the server's stdout is the JSON-RPC channel:
every line on it must be a JSON-RPC message. FlowBook's own log and timing
lines (the timing summary is written at exit) belong on stderr."""

import json
import os
import subprocess
import sys

import nbformat
import pytest

pytest.importorskip("mcp.server.mcpserver")
from mcp.types import LATEST_PROTOCOL_VERSION  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _request(i, method, params=None):
    msg = {"jsonrpc": "2.0", "id": i, "method": method}
    if params is not None:
        msg["params"] = params
    return json.dumps(msg) + "\n"


def test_stdout_carries_only_json_rpc(tmp_path):
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell("x = 1"), nbformat.v4.new_code_cell("y = x + 1")]
    path = tmp_path / "nb.ipynb"
    nbformat.write(nb, str(path))

    env = {**os.environ,
           "PYTHONPATH": REPO + os.pathsep + os.environ.get("PYTHONPATH", ""),
           "FLOWBOOK_TIMINGS_FILE": str(tmp_path / "times.json")}
    proc = subprocess.Popen(
        [sys.executable, "-m", "flowbook.mcp.server"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=env, cwd=str(tmp_path),
    )
    replies = {}

    def call(i, method, params=None):
        proc.stdin.write(_request(i, method, params))
        proc.stdin.flush()
        while True:
            line = proc.stdout.readline()
            assert line, "server closed stdout early; stderr:\n" + proc.stderr.read()
            msg = json.loads(line)  # any non-JSON line on stdout fails here
            if msg.get("id") == i:
                replies[i] = msg
                return msg

    try:
        call(1, "initialize", {
            "protocolVersion": LATEST_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        })
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        proc.stdin.flush()
        tools = call(2, "tools/list", {})["result"]["tools"]
        assert any(t["name"] == "load_notebook" for t in tools)
        for i, (name, args) in enumerate([("load_notebook", {"path": str(path)}),
                                          ("run_all_cells", {}),
                                          ("close_notebook", {})], start=3):
            reply = call(i, "tools/call", {"name": name, "arguments": args})
            assert "error" not in reply, reply
        proc.stdin.close()
        rest, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
    for line in rest.splitlines():
        if line.strip():
            json.loads(line)
    # The timing summary written at exit went to stderr.
    assert "Output timer data saved" in err
