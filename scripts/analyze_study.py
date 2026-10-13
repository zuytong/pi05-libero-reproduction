"""Validate an immutable local study snapshot and summarize its measurements."""

import argparse
import hashlib
import json
import math
import pathlib
import re
import statistics


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=pathlib.Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    progress = json.loads((root / "progress.json").read_text(encoding="utf-8"))
    assert progress["status"] == "complete"
    assert progress["source_hashes_before"] == progress["source_hashes_after"]
    manifest = json.loads((root / "export-manifest.json").read_text(encoding="utf-8"))
    verified = 0
    for record in manifest["files"]:
        path = root / record["relative"]
        assert path.resolve().is_relative_to(root) and path.is_file()
        assert path.stat().st_size == record["size"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
        verified += 1
    video_verification = json.loads((root / "video-verification.json").read_text(encoding="utf-8"))
    assert video_verification["checked"] == 150
    assert video_verification["all_video_lengths_and_fps_match"]
    summaries = []
    indexed = {}
    expected_keys = {(task, trial) for task in range(10) for trial in range(5)}
    for run in progress["runs"]:
        k = run["replan_steps"]
        folder = root / ("k%d" % k)
        episodes = read_rows(folder / "episodes.jsonl")
        requests = read_rows(folder / "requests.jsonl")
        assert len(episodes) == 50 and len({(r["task_id"], r["trial_id"]) for r in episodes}) == 50
        indexed[k] = {(r["task_id"], r["trial_id"]): r for r in episodes}
        assert set(indexed[k]) == expected_keys
        request_groups = {key: [] for key in expected_keys}
        for index, request in enumerate(requests):
            assert request["request_index"] == index
            assert request["actions_shape"] == [10, 7]
            assert len(request["selected_actions"]) == k
            request_groups[(request["task_id"], request["trial_id"])].append(request)
        step_groups = {key: [] for key in expected_keys}
        for row in read_rows(folder / "steps.jsonl"):
            step_groups[(row["task_id"], row["trial_id"])].append(row)
        videos = sorted((folder / "videos").glob("*.mp4"))
        assert len(videos) == 50
        for episode in episodes:
            key = (episode["task_id"], episode["trial_id"])
            traces = step_groups[key]
            controlled = [row for row in traces if row["controlled"]]
            assert len(traces) == episode["environment_steps"] == episode["control_steps"] + 10
            assert len(controlled) == episode["control_steps"]
            assert [row["control_step"] for row in controlled] == list(range(1, len(controlled)+1))
            assert controlled[-1]["goals"] == episode["final_goals"]
            assert all(episode["final_goals"]) == episode["success"]
            assert episode["success"] or episode["control_steps"] == 520
            queries = request_groups[key]
            assert len(queries) == episode["requests"] == math.ceil(episode["control_steps"] / k)
            assert [row["control_step_before"] for row in queries] == list(range(0, len(controlled), k))
            planned = [action for request in queries for action in request["selected_actions"]]
            assert [row["action"] for row in controlled] == planned[:len(controlled)]
            assert abs(sum(row["seconds"] for row in queries) - episode["request_seconds"]) < 1e-7
            matching = [path for path in videos if path.name.startswith("task%02d_trial%03d_" % key)]
            assert len(matching) == 1
            assert matching[0].name.endswith("_success.mp4" if episode["success"] else "_failure.mp4")
            episode["video_relative"] = matching[0].relative_to(root).as_posix()
        log = (root / ("evaluation_k%d.log" % k)).read_text(encoding="utf-8")
        reported = [value == "True" for value in re.findall(r"INFO:root:Success: (True|False)", log)]
        assert reported == [episode["success"] for episode in episodes]
        rates = re.findall(r"INFO:root:Total success rate: ([0-9.]+)", log)
        assert rates and float(rates[-1]) == sum(reported) / 50
        assert "INFO:root:Total episodes: 50" in log
        assert run["exit_code"] == 0 and run["successes"] == sum(reported)
        warm = [request["seconds"] for request in requests[1:]]
        tasks = []
        for task_id in range(10):
            rows = [episode for episode in episodes if episode["task_id"] == task_id]
            tasks.append({"task_id":task_id, "language":rows[0]["language"],
                          "successes":sum(row["success"] for row in rows), "episodes":5,
                          "control_steps":sum(row["control_steps"] for row in rows),
                          "requests":sum(row["requests"] for row in rows)})
        moka = []
        for episode in episodes:
            if episode["task_id"] != 8:
                continue
            truth = episode["goal_first_true_step"]
            ever_on = sum(value is not None for value in truth[:2])
            stage = "success" if episode["success"] else (
                "no_pot_ever_on" if ever_on == 0 else
                "one_pot_ever_on" if ever_on == 1 else "both_pots_ever_on_but_no_final_success")
            if not episode["success"] and not episode["final_goals"][2]:
                stage += "_stove_off_at_end"
            moka.append(dict(episode, stage=stage))
        summaries.append({
            "replan_steps":k, "successes":sum(reported), "episodes":50,
            "success_rate":sum(reported)/50, "requests":len(requests),
            "control_steps":sum(row["control_steps"] for row in episodes),
            "environment_steps":sum(row["environment_steps"] for row in episodes),
            "evaluation_seconds":run["evaluation_seconds"], "model_load_seconds":run["model_load_seconds"],
            "request_seconds_total":sum(row["seconds"] for row in requests),
            "first_request_seconds":requests[0]["seconds"],
            "warm_request_mean_seconds":statistics.mean(warm),
            "warm_request_median_seconds":statistics.median(warm),
            "warm_request_p95_seconds":percentile(warm,.95),
            "environment_seconds":sum(row["environment_seconds"] for row in episodes),
            "mean_success_control_steps":statistics.mean(row["control_steps"] for row in episodes if row["success"]),
            "tasks":tasks, "moka_episodes":moka,
        })
    pairs = []
    for first, second in [(1,5),(1,10),(5,10)]:
        counts = {"both_success":0,"first_only":0,"second_only":0,"both_failure":0}
        discordant = []
        for key in sorted(expected_keys):
            a,b = indexed[first][key],indexed[second][key]
            for field in ["initial_state_sha256","language","goals"]:
                assert a[field] == b[field]
            label = ("both_success" if a["success"] and b["success"] else
                     "first_only" if a["success"] else "second_only" if b["success"] else "both_failure")
            counts[label] += 1
            if a["success"] != b["success"]:
                discordant.append({"task_id":key[0],"trial_id":key[1],
                                   "first_success":a["success"],"second_success":b["success"]})
        pairs.append({"first":first,"second":second,"counts":counts,"discordant":discordant})
    summary = {"source":"comparison_results","conditions":summaries,"paired_initial_states":pairs,
               "total_episodes":150,"total_successes":sum(row["successes"] for row in summaries),
               "progress":progress}
    verification = {"status":"passed", "verified_sha256_files":verified, "episodes":150,
                    "videos":150, "initial_state_pairs":50, "conditions":[1,5,10],
                    "checked":["packaged snapshot SHA-256","source hashes unchanged","episode/log/video outcomes",
                               "video frame count and FPS","step/request counts","executed action prefixes",
                               "goal predicate outcomes","paired initial state hashes and definitions"]}
    (root.parent / "comparison-summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    (root.parent / "comparison-verification.json").write_text(json.dumps(verification,indent=2),encoding="utf-8")
    print(json.dumps({"verification":verification,"conditions":[{key:row[key] for key in
                      ["replan_steps","successes","requests","control_steps","evaluation_seconds",
                       "first_request_seconds","warm_request_median_seconds"]} for row in summaries]}))


if __name__ == "__main__":
    main()
