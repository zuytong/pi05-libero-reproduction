"""Validate a complete ten-task LIBERO evaluation and save its summary."""

import argparse
import csv
import json
import math
import re
from pathlib import Path


def summarize(text: str, trials: int) -> dict:
    if not 1 <= trials <= 50:
        raise ValueError("Trials per task must be between 1 and 50.")
    if re.search(r"Caught exception:|Traceback \(most recent call last\):|^ERROR", text, re.MULTILINE):
        raise ValueError("The evaluation contains runtime errors; do not report it as a complete result.")

    tasks = []
    task_name = None
    for line in text.splitlines():
        match = re.search(r"(?:^|\s)Task: (.+)", line)
        if match:
            task_name = match.group(1).strip()
        match = re.search(r"Current task success rate: ([0-9.eE+-]+)", line)
        if match:
            rate = float(match.group(1))
            successes = round(rate * trials)
            if task_name is None or not 0 <= rate <= 1 or not math.isclose(rate * trials, successes, abs_tol=1e-6):
                raise ValueError("Invalid per-task result.")
            tasks.append({"task": task_name, "successes": successes, "episodes": trials, "success_rate": rate})

    totals = re.findall(r"Total success rate: ([0-9.eE+-]+)", text)
    counts = re.findall(r"Total episodes: ([0-9]+)", text)
    durations = re.findall(r"Evaluation elapsed seconds: ([0-9.]+)", text)
    suites = re.findall(r"Task suite: (\S+)", text)
    if len(tasks) != 10 or len({task["task"] for task in tasks}) != 10:
        raise ValueError("Expected exactly ten distinct completed tasks.")
    if not all(len(values) == 1 for values in [totals, counts, durations, suites]):
        raise ValueError("Expected one complete evaluation per log, including its elapsed time.")
    if suites[0] not in {"libero_spatial", "libero_object", "libero_goal", "libero_10"}:
        raise ValueError("Only the four documented ten-task suites are supported.")
    episodes = int(counts[0])
    successes = sum(task["successes"] for task in tasks)
    elapsed = float(durations[0])
    if episodes != 10 * trials or not math.isclose(float(totals[0]), successes / episodes, abs_tol=1e-6):
        raise ValueError("Total and per-task results disagree.")
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Invalid elapsed time.")
    return {
        "suite": suites[0],
        "episodes": episodes,
        "successes": successes,
        "success_rate": successes / episodes,
        "elapsed_seconds": elapsed,
        "seconds_per_episode": elapsed / episodes,
        "tasks": tasks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--trials-per-task", type=int, required=True)
    args = parser.parse_args()
    result = summarize(args.log.read_text(encoding="utf-8"), args.trials_per_task)
    json_path = args.log.with_suffix(".summary.json")
    csv_path = args.log.with_suffix(".tasks.csv")
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["task", "successes", "episodes", "success_rate"])
        writer.writeheader()
        writer.writerows(result["tasks"])
    print(f"Suite: {result['suite']}")
    print(f"Successes: {result['successes']}/{result['episodes']} ({result['success_rate']:.1%})")
    print(f"Elapsed: {result['elapsed_seconds']:.1f} seconds; mean: {result['seconds_per_episode']:.2f} seconds/episode")
    print(f"Saved {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
