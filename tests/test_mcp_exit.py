import subprocess
import sys

from agent_breakpoint.proxy.mcp import wrap_stdio_command


def test_the_proxy_exits_when_its_server_dies():
    """Otherwise a server that fails to start looks like one that never answers."""
    code = "print('{\"id\": 1}', flush=True); raise SystemExit(3)"
    cmd = wrap_stdio_command("s", [sys.executable, "-c", code])
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert proc.wait(timeout=20) == 3  # with stdin still open
        assert '"id": 1' in proc.stdout.read()  # what it said first still arrives
    finally:
        proc.kill()
