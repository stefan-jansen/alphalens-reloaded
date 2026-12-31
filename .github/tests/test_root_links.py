import functools
import http.server
import subprocess
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SECURITY_URL = "https://github.com/ml4t/ecosystem/blob/main/SECURITY.md"


@pytest.mark.parametrize("broken", ["missing.html", "security.html#missing-anchor"])
def test_contributor_security_link_rejects_missing_page_and_anchor(tmp_path, broken):
    content = (ROOT / "CONTRIBUTING.md").read_text()
    assert SECURITY_URL in content
    (tmp_path / "security.html").write_text(
        '<h1 id="private-report">Private report</h1>'
    )
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=tmp_path
    )
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        origin = f"http://127.0.0.1:{server.server_port}/"
        document = tmp_path / "CONTRIBUTING.md"

        def check(target):
            document.write_text(content.replace(SECURITY_URL, origin + target))
            return subprocess.run(
                [
                    "lychee",
                    "--config",
                    str(ROOT / ".github/lychee.toml"),
                    "--no-progress",
                    "--include-fragments",
                    "--timeout",
                    "5",
                    "--max-retries",
                    "0",
                    "--exclude",
                    ".*",
                    "--include",
                    r"^http://127\.0\.0\.1:",
                    str(document),
                ],
                capture_output=True,
                text=True,
            )

        try:
            passing = check("security.html#private-report")
            assert passing.returncode == 0, passing.stdout + passing.stderr
            failing = check(broken)
            assert failing.returncode != 0, failing.stdout + failing.stderr
        finally:
            server.shutdown()
            worker.join()
