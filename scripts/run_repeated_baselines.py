"""Run two declared policy-seed repeats and combine them with a verified historical baseline."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import datetime
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import socket
import statistics
import subprocess
import time
import urllib.request

from summarize_eval import summarize

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
LIMITS = dict(zip(SUITES, [220, 280, 300, 520]))
OFFICIAL = dict(zip(SUITES, [98.8, 98.2, 98.0, 92.4]))
REVISION = "215abfb217dbac7d5f1273282331b9b1866c0479"
OLD_NAMES = {
    "libero_spatial": "libero_spatial_n50_seed7_20261010_105031",
    "libero_object": "libero_object_n50_seed7_20261012_100029",
    "libero_goal": "libero_goal_n50_seed7_20261012_113116",
    "libero_10": "libero_10_n50_seed7_20261012_124027",
}


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def source_hashes(root):
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in
            ["examples/libero/main_recorded.py", "src/openpi/policies/policy.py",
             "src/openpi/policies/policy_config.py", "scripts/serve_policy.py", "src/openpi/training/config.py"]}


def validate_log(text):
    result = summarize(text, 50)
    flags = re.findall(r"Success: (True|False)", text)
    assert len(flags) == 500
    assert sum(flag == "True" for flag in flags) == result["successes"]
    for index, task in enumerate(result["tasks"]):
        assert task["successes"] == sum(flag == "True" for flag in flags[index * 50:(index + 1) * 50])
    return result, flags


def verify_checkpoint(work, output):
    import google_crc32c

    identity = json.loads((work / "results/checkpoint-integrity.json").read_text(encoding="utf-8"))
    assert identity["prefix"] == "checkpoints/pi05_libero/" and len(identity["objects"]) == 16
    checkpoint = work / "models/openpi-assets/checkpoints/pi05_libero"
    for item in identity["objects"]:
        assert item["name"].startswith(identity["prefix"])
        relative = PurePosixPath(item["name"][len(identity["prefix"]):])
        assert not relative.is_absolute() and ".." not in relative.parts
        path = checkpoint.joinpath(*relative.parts)
        assert path.stat().st_size == int(item["size"]), str(path)
        digest = google_crc32c.Checksum()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        assert base64.b64encode(digest.digest()).decode() == item["crc32c"], str(path)
    proof = {"status": "passed", "objects": 16, "identity_sha256": hashlib.sha256(
        (work / "results/checkpoint-integrity.json").read_bytes()).hexdigest(), "verified_utc": utc_now(),
        "identity": identity}
    write_json(output / "checkpoint-verification.json", proof)


def stop_owned(process):
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=15)


def validate_videos(directory, suite, flags):
    videos = sorted((directory / "videos").glob("*.mp4"))
    assert len(videos) == 500

    def inspect(path):
        match = re.fullmatch(r"task(\d{2})_trial(\d{3})_.+_(success|failure)\.mp4", path.name)
        assert match, path.name
        task, trial = int(match[1]), int(match[2])
        assert 0 <= task < 10 and 0 <= trial < 50
        assert (match[3] == "success") == (flags[task * 50 + trial] == "True")
        metadata = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=width,height,avg_frame_rate,nb_frames,duration", "-of", "json", str(path)],
                                  capture_output=True, text=True, check=True)
        stream = json.loads(metadata.stdout)["streams"][0]
        assert stream["width"] == stream["height"] == 224
        assert Fraction(stream["avg_frame_rate"]) == 10
        frames = int(stream["nb_frames"])
        assert 0 < frames <= LIMITS[suite]
        assert abs(float(stream["duration"]) - frames / 10) < .03
        decoded = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"],
                                 capture_output=True, text=True)
        assert decoded.returncode == 0 and not decoded.stderr.strip(), path.name
        return {"task_id": task, "trial_id": trial, "success": match[3] == "success",
                "video": path.name, "frames": frames, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    with ThreadPoolExecutor(max_workers=4) as executor:
        rows = list(executor.map(inspect, videos))
    assert len({(row["task_id"], row["trial_id"]) for row in rows}) == 500
    write_json(directory / "video-validation.json", {"status": "passed", "full_decode": True, "videos": rows})


def aggregate(output, state):
    completed = [row for row in state["runs"] if row["status"] in ("complete", "verified_reused")]
    suite_rows = []
    for suite in SUITES:
        rows = [row for row in completed if row["suite"] == suite]
        values = [row["summary"]["success_rate"] * 100 for row in rows]
        if not values:
            continue
        suite_rows.append({"suite": suite, "completed_groups": len(rows), "planned_groups": 3,
                           "mean_percent": statistics.mean(values),
                           "sample_std_percentage_points": statistics.stdev(values) if len(values) > 1 else None,
                           "official_reference_percent": OFFICIAL[suite],
                           "difference_percentage_points": statistics.mean(values) - OFFICIAL[suite],
                           "groups": [{"policy_seed": row["policy_seed"], "successes": row["summary"]["successes"],
                                       "episodes": 500, "source": row.get("source", "new_run")} for row in rows]})
    value = {"batch_status": state["status"], "updated_utc": utc_now(), "client_seed": 7,
             "policy_seeds": [0, 1, 2], "historical_seed_0_reused": True, "suites": suite_rows,
             "new_episodes_complete": sum(row["summary"]["episodes"] for row in completed if row["policy_seed"] != 0),
             "statistical_unit": "Policy-seed repetition on the same fixed 50 initial states per task"}
    write_json(output / "aggregate.json", value)
    lines = ["# Repeated LIBERO baseline results", "", "Status: " + state["status"], "",
             "Client seed 7; policy seeds 0, 1, 2; seed 0 is the historical baseline.", "",
             "| Suite | Groups complete | Mean (%) | Sample std (pp) | Official (%) |", "|---|---:|---:|---:|---:|"]
    for row in suite_rows:
        deviation = "pending" if row["sample_std_percentage_points"] is None else "%.3f" % row["sample_std_percentage_points"]
        lines.append("| %s | %d/3 | %.3f | %s | %.1f |" %
                     (row["suite"], row["completed_groups"], row["mean_percent"], deviation, row["official_reference_percent"]))
    lines.extend(["", "All declared groups are retained; no selection by closeness to the reference.",
                  "These repetitions reuse the same initial-state catalog and are not new independent scenes."])
    (output / "aggregate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def signal_stop(signum, frame):
    raise InterruptedError("Batch interrupted by signal %d" % signum)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=Path("/data/pi_libero"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--baseline-root", type=Path)
    args = parser.parse_args()
    work, output = args.work.resolve(), args.output.resolve()
    assert output.is_relative_to(work / "results") and not output.exists()
    assert shutil.disk_usage(work).free > 3 * 1024 ** 3
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
    output.mkdir()
    root = work / "openpi"
    scripts = Path(__file__).resolve().parent
    for name in ["serve_seeded.py", "preflight_states.py", "summarize_eval.py", "run_repeated_baselines.py"]:
        shutil.copy2(scripts / name, output / name)
    state = {"status": "preflight", "started_utc": utc_now(), "output": str(output),
             "orchestrator_pid": os.getpid(), "port": args.port, "client_seed": 7, "policy_seeds": [0, 1, 2],
             "new_policy_seeds": [1, 2], "trials_per_task": 50, "replan_steps": 5,
             "source_hashes_before": source_hashes(root), "runs": [], "planned_new_episodes": 4000}
    write_json(output / "progress.json", state)
    model_python, sim_python = str(root / ".venv/bin/python"), str(work / "libero-venv/bin/python")
    model, evaluator = None, None
    signal.signal(signal.SIGTERM, signal_stop)
    signal.signal(signal.SIGINT, signal_stop)
    started = time.perf_counter()
    try:
        assert subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip() == REVISION
        write_json(output / "hardware.json", {
            "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                            "--format=csv,noheader"], text=True).strip(),
            "os_release": Path("/etc/os-release").read_text(), "checked_utc": utc_now()})
        verify_checkpoint(work, output)
        subprocess.run([sim_python, str(output / "preflight_states.py"), "--output",
                        str(output / "initial-state-catalog.json")], cwd=root, check=True)
        for label, python in [("server", model_python), ("libero", sim_python)]:
            with (output / (label + "-packages.txt")).open("w") as stream:
                subprocess.run(["uv", "pip", "freeze", "--python", python], stdout=stream, check=True)
        for suite in SUITES:
            old = args.baseline_root / suite if args.baseline_root is not None else work / "results" / OLD_NAMES[suite]
            settings = dict(line.split("=", 1) for line in (old / "config.txt").read_text().splitlines() if "=" in line)
            for key, expected in {"model": "pi05_libero", "suite": suite, "seed": "7", "trials_per_task": "50",
                                  "replan_steps": "5", "server_history": "fresh_server_without_probe",
                                  "exit_status": "0", "log_exit_status": "0"}.items():
                assert settings[key] == expected
            summary, flags = validate_log((old / "eval.log").read_text(encoding="utf-8"))
            assert summary == json.loads((old / "eval.summary.json").read_text(encoding="utf-8"))
            destination = output / "reused_seed_0" / suite
            destination.mkdir(parents=True)
            for name in ["config.txt", "eval.log", "eval.summary.json", "eval.tasks.csv"]:
                shutil.copy2(old / name, destination / name)
            state["runs"].append({"policy_seed": 0, "suite": suite, "status": "verified_reused", "source": str(old),
                                  "seed_provenance": "Pinned Policy default key 0 and recorded fresh server without probe",
                                  "summary": summary})
        aggregate(output, state)

        for seed in [1, 2]:
            for suite in SUITES:
                if (output / "STOP").exists():
                    raise InterruptedError("User stop marker detected")
                assert shutil.disk_usage(work).free > 2 * 1024 ** 3
                directory = output / ("policy_seed_%d" % seed) / suite
                directory.mkdir(parents=True)
                run = {"policy_seed": seed, "suite": suite, "status": "loading", "directory": str(directory),
                       "started_utc": utc_now(), "episodes_completed": 0}
                state["runs"].append(run)
                state["status"] = "running"
                write_json(output / "progress.json", state)
                load_started = time.perf_counter()
                with (directory / "server.log").open("w") as server_log, (directory / "eval.log").open("w") as eval_log:
                    model = subprocess.Popen([model_python, str(output / "serve_seeded.py"), "--root", str(root),
                                              "--policy-seed", str(seed), "--proof", str(directory / "seed-proof.json"),
                                              "--env", "LIBERO", "--port", str(args.port), "policy:checkpoint",
                                              "--policy.config", "pi05_libero", "--policy.dir",
                                              str(work / "models/openpi-assets/checkpoints/pi05_libero")],
                                             cwd=root, stdout=server_log, stderr=subprocess.STDOUT, start_new_session=True)
                    run["owned_server_pid"] = model.pid
                    write_json(output / "progress.json", state)
                    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    deadline = time.monotonic() + 900
                    ready = False
                    while time.monotonic() < deadline:
                        if model.poll() is not None:
                            raise RuntimeError("Model server exited during loading")
                        try:
                            with opener.open("http://127.0.0.1:%d/healthz" % args.port, timeout=2) as response:
                                ready = response.status == 200
                        except OSError:
                            pass
                        if ready:
                            break
                        if (output / "STOP").exists():
                            raise InterruptedError("User stop marker detected")
                        time.sleep(2)
                    if not ready:
                        raise RuntimeError("Model loading timed out")
                    proof = json.loads((directory / "seed-proof.json").read_text())
                    assert proof["policy_seed"] == seed and proof["inference_calls_before_seed"] == 0
                    run["model_load_seconds"] = time.perf_counter() - load_started
                    run["status"] = "evaluating"
                    write_json(directory / "config.json", {"client_seed": 7, "policy_seed": seed, "suite": suite,
                                                            "trials_per_task": 50, "replan_steps": 5,
                                                            "server_history": "fresh_server_without_probe", "render_backend": "egl"})
                    eval_started = time.perf_counter()
                    evaluator = subprocess.Popen([sim_python, "examples/libero/main_recorded.py", "--args.host", "127.0.0.1",
                                                  "--args.port", str(args.port), "--args.task-suite-name", suite,
                                                  "--args.num-trials-per-task", "50", "--args.replan-steps", "5",
                                                  "--args.seed", "7", "--args.video-out-path", str(directory / "videos")],
                                                 cwd=root, stdout=eval_log, stderr=subprocess.STDOUT, start_new_session=True)
                    run["owned_evaluator_pid"] = evaluator.pid
                    write_json(output / "progress.json", state)
                    while evaluator.poll() is None:
                        if model.poll() is not None:
                            raise RuntimeError("Model exited during evaluation")
                        if (output / "STOP").exists():
                            raise InterruptedError("User stop marker detected")
                        if shutil.disk_usage(work).free < 2 * 1024 ** 3:
                            raise RuntimeError("Data disk has less than 2 GiB free")
                        text = (directory / "eval.log").read_text(encoding="utf-8", errors="replace")
                        flags = re.findall(r"Success: (True|False)", text)
                        run.update({"episodes_completed": len(flags), "successes_so_far": flags.count("True"),
                                    "evaluation_elapsed_seconds": time.perf_counter() - eval_started})
                        write_json(output / "progress.json", state)
                        time.sleep(15)
                    run["evaluation_seconds"] = time.perf_counter() - eval_started
                    run["exit_code"] = evaluator.returncode
                    if evaluator.returncode:
                        raise RuntimeError("Evaluator exited with a nonzero status")
                    evaluator = None
                    stop_owned(model)
                    model = None

                run["status"] = "validating"
                write_json(output / "progress.json", state)
                validation_started = time.perf_counter()
                summary, flags = validate_log((directory / "eval.log").read_text(encoding="utf-8"))
                validate_videos(directory, suite, flags)
                write_json(directory / "eval.summary.json", summary)
                assert source_hashes(root) == state["source_hashes_before"]
                run.update({"status": "complete", "summary": summary, "episodes_completed": 500,
                            "validation_seconds": time.perf_counter() - validation_started, "finished_utc": utc_now()})
                state["completed_new_episodes"] = sum(item["summary"]["episodes"] for item in state["runs"]
                                                       if item["status"] == "complete")
                write_json(output / "progress.json", state)
                aggregate(output, state)
        state["status"] = "complete"
        state["source_hashes_after"] = source_hashes(root)
    except BaseException as error:
        state["status"] = "stopped" if isinstance(error, (InterruptedError, KeyboardInterrupt)) else "failed"
        state["error"] = repr(error)
        if state["runs"] and state["runs"][-1]["status"] not in ("complete", "verified_reused"):
            state["runs"][-1]["status"] = state["status"]
        raise
    finally:
        stop_owned(evaluator)
        stop_owned(model)
        state["total_seconds"] = time.perf_counter() - started
        state["finished_utc"] = utc_now()
        write_json(output / "progress.json", state)
        aggregate(output, state)


if __name__ == "__main__":
    main()
