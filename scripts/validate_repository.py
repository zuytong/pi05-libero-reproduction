"""Verify packaged experiment evidence without GPU inference or external dependencies."""

import ast
import csv
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

from summarize_eval import summarize

ROOT = Path(__file__).resolve().parents[1]


class AssetParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.references = []

    def handle_starttag(self, tag, attributes):
        for name, value in attributes:
            if name in ("src", "href") and value:
                self.references.append(value)


def check_reference(page, reference):
    parsed = urlsplit(reference)
    if parsed.scheme or not parsed.path:
        return 0
    target = (page.parent / unquote(parsed.path)).resolve()
    assert target.is_relative_to(ROOT), (page, reference, "outside repository")
    assert target.exists(), (page, reference, "missing target")
    return 1


def main():
    assert sys.version_info >= (3, 11), "Use Python 3.11 or later for offline validation"
    baseline = []
    for directory in sorted((ROOT / "results/baseline").iterdir()):
        if not directory.is_dir():
            continue
        text = (directory / "eval.log").read_text(encoding="utf-8")
        actual = summarize(text, 50)
        reported = json.loads((directory / "eval.summary.json").read_text(encoding="utf-8"))
        assert actual == reported, directory.name
        outcomes = re.findall(r"Success: (True|False)", text)
        assert len(outcomes) == 500
        assert sum(value == "True" for value in outcomes) == actual["successes"]
        for index, task in enumerate(actual["tasks"]):
            assert sum(value == "True" for value in outcomes[index * 50:(index + 1) * 50]) == task["successes"]
        with (directory / "eval.tasks.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 10
        for row, task in zip(rows, actual["tasks"]):
            assert row["task"] == task["task"]
            assert int(row["successes"]) == task["successes"]
            assert int(row["episodes"]) == task["episodes"]
        baseline.append({"suite": actual["suite"], "episodes": actual["episodes"], "successes": actual["successes"]})
    assert len(baseline) == 4
    assert sum(row["successes"] for row in baseline) == 1944
    expected = json.loads((ROOT / "results/baseline/overview.json").read_text(encoding="utf-8"))
    assert {row["suite"]: row["successes"] for row in expected} == {row["suite"]: row["successes"] for row in baseline}

    subprocess.run([sys.executable, str(ROOT / "scripts/analyze_study.py"),
                    "--root", str(ROOT / "learning/comparison_results")], check=True)
    comparison = json.loads((ROOT / "learning/comparison-verification.json").read_text(encoding="utf-8"))
    assert comparison["status"] == "passed"

    from analyze_repeats import analyze
    repeated = analyze(ROOT / "results/repeated_baselines")
    repeated_report = json.loads((ROOT / "results/repeated-baseline-analysis.json").read_text(encoding="utf-8"))
    assert repeated["overall"] == repeated_report["overall"]
    assert repeated["suites"] == repeated_report["suites"]
    assert repeated["tasks"] == repeated_report["tasks"]
    for suite in repeated["suites"]:
        directory = ROOT / "results/repeated_baselines/reused_seed_0" / suite["suite"]
        assert (directory / "eval.log").read_bytes() == (ROOT / "results/baseline" / suite["suite"] / "eval.log").read_bytes()

    references = 0
    pages = 0
    for page in ROOT.rglob("*.html"):
        parser = AssetParser()
        parser.feed(page.read_text(encoding="utf-8-sig"))
        references += sum(check_reference(page, target) for target in parser.references)
        pages += 1
    for page in ROOT.rglob("*.md"):
        text = page.read_text(encoding="utf-8-sig")
        for reference in re.findall(r"\]\(([^\s)]+)\)", text):
            references += check_reference(page, reference)

    source_files = 0
    for path in (ROOT / "scripts").glob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        source_files += 1

    findings = []
    sensitive = {
        "private_key": r"BEGIN (?:OPENSSH|RSA|EC) PRIVATE KEY",
        "github_token": r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b",
        "personal_path": r"(?:C:[/\\]Users[/\\]|E:[/\\]AAAwork[/\\])",
        "server_address": r"(?<!\d)(?!(?:127\.|0\.0\.0\.0|255\.255\.255\.255))(?:\d{1,3}\.){3}\d{1,3}(?!\d)",
    }
    forbidden_extensions = {".pem", ".key", ".zip", ".gz", ".safetensors", ".pt", ".pth"}
    for path in ROOT.rglob("*"):
        if not path.is_file() or {".git", "__pycache__"}.intersection(path.relative_to(ROOT).parts):
            continue
        assert path.suffix not in forbidden_extensions, path
        assert path.stat().st_size < 50 * 1024 * 1024, path
        if path.suffix in (".png", ".mp4") or path.name == "validate_repository.py":
            continue
        text = path.read_text(encoding="utf-8-sig")
        for kind, pattern in sensitive.items():
            if kind == "server_address" and path.suffix not in (".log", ".html", ".md"):
                continue
            if re.search(pattern, text):
                findings.append({"path": path.relative_to(ROOT).as_posix(), "kind": kind})
    assert not findings, findings

    result = {"status": "passed", "baseline_episodes": 2000, "baseline": baseline,
              "comparison_episodes": comparison["episodes"], "paired_initial_states": 50,
              "repeated_baseline_episodes": repeated["overall"]["episodes"],
              "repeated_baseline_successes": repeated["overall"]["successes"],
              "repeated_baseline_metadata_files": repeated["verification"]["packaged_files_hashed"],
              "packaged_sha256_files": comparison["verified_sha256_files"],
              "html_pages": pages, "local_references": references,
              "python_sources_parsed": source_files, "privacy_findings": findings,
              "validation_scope": "Offline evidence validation; no GPU rerun or fresh video decoding"}
    (ROOT / "results/repository-validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
