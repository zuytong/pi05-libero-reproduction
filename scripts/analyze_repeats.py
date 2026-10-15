"""Recompute three policy-seed baseline repeats and optionally verify the full video archive."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re
import statistics

from summarize_eval import summarize

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
OFFICIAL = dict(zip(SUITES, [98.8, 98.2, 98.0, 92.4]))


def analyze(root, evidence_root=None):
    manifest = json.loads((root / "export-manifest.json").read_text(encoding="utf-8"))
    file_records = {row["relative"]: row for row in manifest["files"]}
    assert len(file_records) == len(manifest["files"])
    checked = 0
    videos_checked = 0
    for record in manifest["files"]:
        relative = Path(record["relative"])
        if relative.suffix == ".mp4":
            if evidence_root is None:
                continue
            path = evidence_root / relative
            assert path.resolve().is_relative_to(evidence_root.resolve())
            videos_checked += 1
        else:
            path = root / relative
            assert path.resolve().is_relative_to(root.resolve())
        assert path.is_file() and path.stat().st_size == record["size"], relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"], relative
        checked += 1
    assert sum(Path(row["relative"]).suffix == ".mp4" for row in manifest["files"]) == 4000
    if evidence_root is not None:
        assert videos_checked == 4000

    progress = json.loads((root / "progress.json").read_text(encoding="utf-8"))
    assert progress["status"] == "complete" and progress["completed_new_episodes"] == 4000
    assert progress["client_seed"] == 7 and progress["policy_seeds"] == [0, 1, 2]
    assert progress["trials_per_task"] == 50 and progress["replan_steps"] == 5
    assert progress["source_hashes_before"] == progress["source_hashes_after"]
    runs = {(row["policy_seed"], row["suite"]): row for row in progress["runs"]}
    assert set(runs) == set(itertools.product([0, 1, 2], SUITES))
    catalog = json.loads((root / "initial-state-catalog.json").read_text(encoding="utf-8"))
    assert all(len(catalog["suites"][suite]) == 10 and
               all(len(task["initial_states"]) == 50 for task in catalog["suites"][suite]) for suite in SUITES)
    summaries, outcomes = {}, {}
    for seed, suite in runs:
        run = runs[seed, suite]
        directory = root / ("reused_seed_0" if seed == 0 else "policy_seed_%d" % seed) / suite
        text = (directory / "eval.log").read_text(encoding="utf-8")
        summary = summarize(text, 50)
        assert summary == run["summary"] == json.loads((directory / "eval.summary.json").read_text(encoding="utf-8"))
        flags = [item == "True" for item in re.findall(r"Success: (True|False)", text)]
        assert len(flags) == 500 and sum(flags) == summary["successes"]
        for index, task in enumerate(summary["tasks"]):
            assert task["successes"] == sum(flags[index * 50:(index + 1) * 50])
            assert task["task"] == catalog["suites"][suite][index]["language"]
        if seed:
            assert run["status"] == "complete" and run["exit_code"] == 0
            proof = json.loads((directory / "seed-proof.json").read_text(encoding="utf-8"))
            assert proof["policy_seed"] == seed and proof["default_key_data_before"] == [0, 0]
            assert proof["key_data_after"] == [0, seed] and proof["inference_calls_before_seed"] == 0
            config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            assert config["client_seed"] == 7 and config["policy_seed"] == seed and config["replan_steps"] == 5
            video = json.loads((directory / "video-validation.json").read_text(encoding="utf-8"))
            assert video["status"] == "passed" and video["full_decode"] and len(video["videos"]) == 500
            assert {(row["task_id"], row["trial_id"]) for row in video["videos"]} == set(itertools.product(range(10), range(50)))
            for row in video["videos"]:
                assert row["success"] == flags[row["task_id"] * 50 + row["trial_id"]]
                key = (Path("policy_seed_%d" % seed) / suite / "videos" / row["video"]).as_posix()
                expected = file_records[key]
                assert row["sha256"] == expected["sha256"]
        else:
            assert run["status"] == "verified_reused"
        summaries[seed, suite] = summary
        outcomes[seed, suite] = flags

    suite_results, task_results = [], []
    archived = json.loads((root / "aggregate.json").read_text(encoding="utf-8"))
    for suite in SUITES:
        rates = [summaries[seed, suite]["success_rate"] * 100 for seed in [0, 1, 2]]
        result = {"suite": suite, "successes_by_seed": [summaries[seed, suite]["successes"] for seed in [0, 1, 2]],
                  "rates_percent": rates, "pooled_successes": sum(summaries[seed, suite]["successes"] for seed in [0, 1, 2]),
                  "episodes": 1500, "mean_percent": statistics.mean(rates), "sample_std_pp": statistics.stdev(rates),
                  "official_percent": OFFICIAL[suite], "difference_pp": statistics.mean(rates) - OFFICIAL[suite]}
        original = next(row for row in archived["suites"] if row["suite"] == suite)
        assert abs(result["mean_percent"] - original["mean_percent"]) < 1e-10
        assert abs(result["sample_std_pp"] - original["sample_std_percentage_points"]) < 1e-10
        suite_results.append(result)
        for index in range(10):
            successes = [summaries[seed, suite]["tasks"][index]["successes"] for seed in [0, 1, 2]]
            paired = [[outcomes[seed, suite][index * 50 + trial] for seed in [0, 1, 2]] for trial in range(50)]
            task_results.append({"suite": suite, "task_id": index, "task": summaries[0, suite]["tasks"][index]["task"],
                                 "successes_by_seed": successes, "pooled_percent": sum(successes) / 150 * 100,
                                 "failures": 150 - sum(successes),
                                 "initial_states_failed_all_seeds": [index for index, flags in enumerate(paired) if not any(flags)],
                                 "initial_states_with_variable_outcome": sum(any(flags) and not all(flags) for flags in paired)})
    group_totals = [sum(summaries[seed, suite]["successes"] for suite in SUITES) for seed in [0, 1, 2]]
    group_rates = [value / 2000 * 100 for value in group_totals]
    result = {"policy_seeds": [0, 1, 2], "client_seed": 7, "historical_seed_0_reused": True,
              "suites": suite_results, "tasks": task_results,
              "overall": {"successes_by_seed": group_totals, "rates_percent": group_rates,
                          "successes": sum(group_totals), "episodes": 6000,
                          "mean_percent": statistics.mean(group_rates), "sample_std_pp": statistics.stdev(group_rates),
                          "official_percent": statistics.mean(OFFICIAL.values()),
                          "difference_pp": statistics.mean(group_rates) - statistics.mean(OFFICIAL.values())},
              "verification": {"status": "passed", "log_episodes_recomputed": 6000,
                               "packaged_files_hashed": checked - videos_checked, "video_hashes_verified": videos_checked,
                               "historical_video_decode_records": 4000, "fresh_video_decode_performed": False},
              "statistical_unit": "Three policy-seed repetitions using the same 50 initial states per task"}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--evidence-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.root.resolve(), args.evidence_root.resolve() if args.evidence_root else None)
    output = args.output or args.root.parent / "repeated-baseline-analysis.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps({"verification": result["verification"], "overall": result["overall"]}))


if __name__ == "__main__":
    main()
