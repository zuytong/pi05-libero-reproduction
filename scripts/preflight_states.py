"""Record the complete fixed initial-state catalog with the simulation environment."""

import argparse
import hashlib
import json
import pathlib

import numpy as np
from libero.libero import benchmark


def digest(value):
    array = np.ascontiguousarray(value)
    result = hashlib.sha256()
    result.update(str(array.dtype).encode())
    result.update(json.dumps(list(array.shape)).encode())
    result.update(array.tobytes())
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    result = {"client_seed": 7, "trials_per_task": 50, "suites": {}}
    for name in ["libero_spatial", "libero_object", "libero_goal", "libero_10"]:
        suite = benchmark.get_benchmark_dict()[name]()
        assert suite.n_tasks == 10
        tasks = []
        for task_id in range(10):
            states = suite.get_task_init_states(task_id)
            assert len(states) == 50
            tasks.append({"task_id": task_id, "language": suite.get_task(task_id).language,
                          "initial_states": [{"trial_id": index, "sha256": digest(value)}
                                             for index, value in enumerate(states)]})
        result["suites"][name] = tasks
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": "passed", "suites": 4, "tasks": 40, "initial_states": 2000}))


if __name__ == "__main__":
    main()
