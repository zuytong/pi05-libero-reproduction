"""Run isolated model services for a fixed, three-condition LIBERO study."""

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import shutil
import signal
import socket
import subprocess
import time
import urllib.request


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def source_hashes(root):
    names = ["examples/libero/main_recorded.py", "src/openpi/policies/policy.py",
             "src/openpi/policies/libero_policy.py", "src/openpi/training/config.py"]
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}


def stop_owned(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=40)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=20)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=pathlib.Path, default=pathlib.Path("/data/pi_libero"))
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    work = args.work.resolve()
    output = args.output.resolve()
    if not output.is_relative_to(work / "learning") or output.exists():
        raise RuntimeError("Study output must be a new directory under the learning workspace")
    if shutil.disk_usage(work).free < 1024 ** 3:
        raise RuntimeError("At least 1 GiB of free data-disk space is required")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
    output.mkdir(parents=True)
    root = work / "openpi"
    scripts = pathlib.Path(__file__).resolve().parent
    shutil.copy2(scripts / "instrument_eval.py", output / "instrument_eval.py")
    shutil.copy2(pathlib.Path(__file__), output / "run_comparison.py")
    state = {"status": "preflight", "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
             "output": str(output), "port": args.port, "trials_per_task": 5, "seed": 7,
             "conditions": [1, 5, 10], "source_hashes_before": source_hashes(root), "runs": []}
    write_json(output / "progress.json", state)
    sim_python = str(work / "libero-venv/bin/python")
    model_python = str(root / ".venv/bin/python")
    subprocess.run([sim_python, str(output / "instrument_eval.py"), "--root", str(root),
                    "--output", str(output / "observer-validation.json"), "--validate"], check=True, cwd=root)
    started = time.perf_counter()
    process = None
    try:
        for replan in state["conditions"]:
            run = {"replan_steps": replan, "status": "loading"}
            state["runs"].append(run)
            state["status"] = "running"
            write_json(output / "progress.json", state)
            server_started = time.perf_counter()
            with (output / ("server_k%d.log" % replan)).open("w") as server_log:
                process = subprocess.Popen([
                    model_python, "scripts/serve_policy.py", "--env", "LIBERO", "--port", str(args.port),
                    "policy:checkpoint", "--policy.config", "pi05_libero", "--policy.dir",
                    str(work / "models/openpi-assets/checkpoints/pi05_libero")],
                    cwd=root, stdout=server_log, stderr=subprocess.STDOUT, start_new_session=True)
                run["owned_server_pid"] = process.pid
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                ready = False
                deadline = time.monotonic() + 900
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError("Owned model server exited during loading")
                    try:
                        with opener.open("http://127.0.0.1:%d/healthz" % args.port, timeout=2) as response:
                            ready = response.status == 200
                    except (OSError, urllib.error.URLError):
                        pass
                    if ready:
                        break
                    time.sleep(2)
                if not ready:
                    raise RuntimeError("Model health check timed out")
                run["model_load_seconds"] = time.perf_counter() - server_started
                run["status"] = "evaluating"
                write_json(output / "progress.json", state)
                eval_started = time.perf_counter()
                with (output / ("evaluation_k%d.log" % replan)).open("w") as eval_log:
                    result = subprocess.run([sim_python, str(output / "instrument_eval.py"),
                                             "--root", str(root), "--output", str(output / ("k%d" % replan)),
                                             "--port", str(args.port), "--replan-steps", str(replan),
                                             "--trials", "5"], cwd=root, stdout=eval_log, stderr=subprocess.STDOUT)
                run["evaluation_seconds"] = time.perf_counter() - eval_started
                run["exit_code"] = result.returncode
                if result.returncode:
                    raise RuntimeError("Evaluator failed for replan_steps=%d" % replan)
                rows = [json.loads(line) for line in (output / ("k%d" % replan) / "episodes.jsonl").read_text().splitlines()]
                if len(rows) != 50:
                    raise RuntimeError("Incomplete condition")
                run["episodes"] = len(rows)
                run["successes"] = sum(row["success"] for row in rows)
                run["status"] = "complete"
                stop_owned(process)
                process = None
                write_json(output / "progress.json", state)
        state["source_hashes_after"] = source_hashes(root)
        assert state["source_hashes_before"] == state["source_hashes_after"]
        state["status"] = "complete"
    except Exception as error:
        state["status"] = "failed"
        state["error"] = repr(error)
        raise
    finally:
        if process is not None:
            stop_owned(process)
        state["total_seconds"] = time.perf_counter() - started
        state["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        write_json(output / "progress.json", state)


if __name__ == "__main__":
    main()
