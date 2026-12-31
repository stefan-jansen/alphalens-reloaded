import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
POLICY = ROOT / ".ecosystem/scripts/ci_policy.py"
DECISION = ROOT / ".github/scripts/ci_decision.sh"


@pytest.fixture
def checkout(tmp_path):
    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=tmp_path, text=True, stderr=subprocess.PIPE
        ).strip()

    git("init", "-b", "main")
    git("config", "user.name", "CI regression")
    git("config", "user.email", "ci@example.invalid")
    (tmp_path / "README.md").write_text("Installation\n")
    git("add", ".")
    git("commit", "-m", "base")
    return tmp_path, git, git("rev-parse", "HEAD")


@pytest.mark.parametrize(
    "path,expected",
    [
        ("README.md", "true"),
        ("docs/source/api-reference.rst", "true"),
        ("docs/source/conf.py", "false"),
        ("docs/source/notebooks/overview.ipynb", "false"),
        ("docs/source/_static/custom.css", "false"),
        (".github/workflows/unit_tests.yml", "false"),
        ("pyproject.toml", "false"),
        ("src/alphalens/performance.py", "false"),
    ],
)
@pytest.mark.parametrize("event", ["pull_request", "push"])
def test_only_prose_skips_code_checks_in_real_history(checkout, path, expected, event):
    directory, git, base = checkout
    changed = directory / path
    changed.parent.mkdir(parents=True, exist_ok=True)
    changed.write_text("Changed content\n")
    git("add", ".")
    git("commit", "-m", "change")
    head = git("rev-parse", "HEAD")
    payload = directory / "event.json"
    payload.write_text(
        json.dumps(
            {
                "before": base,
                "after": head,
                "pull_request": {"base": {"sha": base}, "head": {"sha": head}},
            }
        )
    )
    output = directory / "output"
    subprocess.run(
        [sys.executable, str(POLICY), "classify"],
        cwd=directory,
        env=dict(
            os.environ,
            GITHUB_EVENT_NAME=event,
            GITHUB_EVENT_PATH=str(payload),
            GITHUB_OUTPUT=str(output),
        ),
        check=True,
    )
    assert output.read_text() == f"docs_only={expected}\n"


def decision(event, docs_only, needs):
    return subprocess.run(
        ["bash", str(DECISION)],
        cwd=ROOT,
        env=dict(
            os.environ,
            GITHUB_EVENT_NAME=event,
            DOCS_ONLY=docs_only,
            NEEDS_JSON=json.dumps(needs),
        ),
        capture_output=True,
        text=True,
    )


def successful_needs(event, docs_only):
    full = event in {"schedule", "workflow_dispatch"}
    return {
        "changes": {"result": "success"},
        "docs": {"result": "success"},
        "test": {"result": "skipped" if full or docs_only == "true" else "success"},
        "compatibility": {"result": "success" if full else "skipped"},
        "coverage": {
            "result": "success" if full or docs_only == "false" else "skipped"
        },
    }


@pytest.mark.parametrize(
    "event,docs_only",
    [
        ("pull_request", "true"),
        ("push", "true"),
        ("pull_request", "false"),
        ("push", "false"),
        ("schedule", "false"),
        ("workflow_dispatch", "false"),
    ],
)
def test_complete_selected_jobs_pass_and_bad_results_never_pass(event, docs_only):
    needs = successful_needs(event, docs_only)
    passing = decision(event, docs_only, needs)
    assert passing.returncode == 0, passing.stderr
    for job, record in needs.items():
        expected = record["result"]
        for wrong in {"success", "skipped", "failure", "cancelled"} - {expected}:
            broken = {**needs, job: {"result": wrong}}
            result = decision(event, docs_only, broken)
            assert result.returncode != 0, (event, docs_only, job, wrong, result.stdout)
        incomplete = {name: result for name, result in needs.items() if name != job}
        assert decision(event, docs_only, incomplete).returncode != 0
    needs["unexpected_job"] = {"result": "failure"}
    assert decision(event, docs_only, needs).returncode != 0


@pytest.mark.parametrize("classification", ["", "unknown", "True"])
def test_missing_classifier_output_cannot_select_docs_path(classification):
    needs = successful_needs("pull_request", "true")
    assert decision("pull_request", classification, needs).returncode != 0
