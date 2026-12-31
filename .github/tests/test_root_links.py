import functools
import http.server
import re
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("broken", ["missing.html", "security.html#missing-anchor"])
@pytest.mark.parametrize("path", ["CONTRIBUTING.md", "docs/maintenance.md"])
def test_production_checker_rejects_missing_prose_page_and_anchor(
    tmp_path, path, broken
):
    content = (ROOT / "CONTRIBUTING.md").read_text()
    repository = tmp_path / "repository"
    repository.mkdir()
    subprocess.run(["git", "init", "--quiet"], cwd=repository, check=True)
    (repository / "README.md").write_text("# Link validation fixture\n")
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
        document = repository / path
        document.parent.mkdir(parents=True, exist_ok=True)

        def check(target):
            url = origin + target
            changed, count = re.subn(
                r"(\[[^\]]+\]\()https?://[^)]+(\))",
                lambda match: match.group(1) + url + match.group(2),
                content,
                count=1,
            )
            if not count:
                changed += f"\n[Link validation case]({url})\n"
            document.write_text(changed)
            subprocess.run(["git", "add", "."], cwd=repository, check=True)
            return subprocess.run(
                [
                    sys.executable,
                    str(ROOT / ".github/scripts/check_prose_links.py"),
                    "--exclude",
                    ".*",
                    "--include",
                    r"^http://127\.0\.0\.1:",
                    str(document),
                ],
                cwd=repository,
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
