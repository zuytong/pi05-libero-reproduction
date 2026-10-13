"""Record an existing LIBERO evaluator without changing its action decisions."""

import argparse
import copy
import hashlib
import importlib.util
import json
import logging
import pathlib
import sys
import time

import numpy as np


def load_evaluator(root):
    path = root / "examples/libero/main_recorded.py"
    spec = importlib.util.spec_from_file_location("original_libero_eval", str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def digest_array(value):
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(json.dumps(list(array.shape)).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def goal_values(environment):
    task = environment.env
    return [bool(task._eval_predicate(goal)) for goal in task.parsed_problem["goal_state"]]


def compact_observation(observation):
    return {
        key: np.asarray(value).tolist()
        for key, value in observation.items()
        if key in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
        or (key.endswith("_pos") and key.startswith("moka_pot"))
    }


class StudyRecorder:
    def __init__(self, output, replan_steps, wait_steps):
        self.output = output
        output.mkdir(parents=True, exist_ok=False)
        self.steps = (output / "steps.jsonl").open("w", buffering=1)
        self.requests = (output / "requests.jsonl").open("w", buffering=1)
        self.episodes = (output / "episodes.jsonl").open("w", buffering=1)
        self.replan_steps = replan_steps
        self.wait_steps = wait_steps
        self.current = None
        self.task_counter = 0
        self.global_request = 0
        self.episode_records = []

    def begin(self, environment, task_id, trial_id, language, initial_state):
        self.current = {
            "task_id": task_id,
            "trial_id": trial_id,
            "language": language,
            "replan_steps": self.replan_steps,
            "initial_state_sha256": digest_array(initial_state),
            "goals": environment.env.parsed_problem["goal_state"],
            "initial_goals": goal_values(environment),
            "environment_steps": 0,
            "control_steps": 0,
            "requests": 0,
            "request_seconds": 0.0,
            "environment_seconds": 0.0,
            "success": False,
            "goal_first_true_step": [None] * len(environment.env.parsed_problem["goal_state"]),
            "goal_true_to_false": [0] * len(environment.env.parsed_problem["goal_state"]),
        }
        self.started = time.perf_counter()
        self.previous_goals = self.current["initial_goals"]
        self.expected_actions = []

    def record_request(self, observation, result, seconds):
        episode = self.current
        if episode is None or self.expected_actions:
            raise RuntimeError("Request must occur after the previous action prefix is exhausted")
        actions = np.asarray(result["actions"])
        if actions.shape != (10, 7) or not np.isfinite(actions).all():
            raise RuntimeError("Unexpected model action shape or non-finite action")
        self.expected_actions = [row.copy() for row in actions[: self.replan_steps]]
        row = {
            "task_id": episode["task_id"], "trial_id": episode["trial_id"],
            "control_step_before": episode["control_steps"],
            "request_index": self.global_request, "seconds": seconds,
            "actions_shape": list(actions.shape),
            "selected_actions": actions[: self.replan_steps].tolist(),
            "observation_state": np.asarray(observation["observation/state"]).tolist(),
            "policy_timing": result.get("policy_timing"),
            "server_timing": result.get("server_timing"),
        }
        self.requests.write(json.dumps(row) + "\n")
        self.global_request += 1
        episode["requests"] += 1
        episode["request_seconds"] += seconds

    def record_step(self, environment, action, observation, done, seconds):
        episode = self.current
        episode["environment_steps"] += 1
        controlled = episode["environment_steps"] > self.wait_steps
        if controlled:
            if not self.expected_actions:
                raise RuntimeError("A controlled action was executed without a recorded model prefix")
            expected = self.expected_actions.pop(0)
            if not np.array_equal(np.asarray(action), expected):
                raise RuntimeError("Executed action differs from its recorded model prefix")
            episode["control_steps"] += 1
        episode["environment_seconds"] += seconds
        goals = goal_values(environment)
        if bool(all(goals)) != bool(done):
            raise RuntimeError("Goal telemetry disagrees with the environment success signal")
        for index, value in enumerate(goals):
            if value and episode["goal_first_true_step"][index] is None:
                episode["goal_first_true_step"][index] = episode["control_steps"]
            if self.previous_goals[index] and not value:
                episode["goal_true_to_false"][index] += 1
        self.previous_goals = goals
        episode["final_goals"] = goals
        episode["success"] = bool(done)
        self.steps.write(json.dumps({
            "task_id": episode["task_id"], "trial_id": episode["trial_id"],
            "environment_step": episode["environment_steps"],
            "control_step": episode["control_steps"], "controlled": controlled,
            "action": np.asarray(action).tolist(), "goals": goals,
            "observation": compact_observation(observation), "step_seconds": seconds,
        }) + "\n")

    def finish(self):
        if self.current is None:
            return
        episode = self.current
        episode["episode_wall_seconds"] = time.perf_counter() - self.started
        episode["unexecuted_prefix_actions"] = len(self.expected_actions)
        expected_requests = (episode["control_steps"] + self.replan_steps - 1) // self.replan_steps
        if episode["requests"] != expected_requests:
            raise RuntimeError("Request count disagrees with the executed action prefix length")
        self.episodes.write(json.dumps(episode) + "\n")
        self.episode_records.append(episode)
        print(json.dumps({"event": "episode", "replan_steps": self.replan_steps,
                          "completed": len(self.episode_records),
                          "successes": sum(row["success"] for row in self.episode_records),
                          "task_id": episode["task_id"], "trial_id": episode["trial_id"]}), flush=True)
        self.current = None

    def close(self):
        self.finish()
        for stream in (self.steps, self.requests, self.episodes):
            stream.close()


class RecordingEnvironment:
    def __init__(self, environment, recorder, task_id, language):
        self.environment = environment
        self.recorder = recorder
        self.task_id = task_id
        self.language = language
        self.trial_id = -1

    def __getattr__(self, name):
        return getattr(self.environment, name)

    def reset(self):
        self.recorder.finish()
        return self.environment.reset()

    def set_init_state(self, initial_state):
        observation = self.environment.set_init_state(initial_state)
        self.trial_id += 1
        self.recorder.begin(self.environment, self.task_id, self.trial_id, self.language, initial_state)
        return observation

    def step(self, action):
        started = time.perf_counter()
        result = self.environment.step(action)
        seconds = time.perf_counter() - started
        self.recorder.record_step(self.environment, action, result[0], result[2], seconds)
        return result

    def close(self):
        self.recorder.finish()
        self.environment.close()


def validate_observer(module, destination):
    suite = module.benchmark.get_benchmark_dict()["libero_10"]()
    task = suite.get_task(8)
    initial_state = suite.get_task_init_states(8)[0]
    environment, language = module._get_libero_env(task, 256, 7)
    try:
        environment.reset()
        environment.set_init_state(initial_state)
        checked = 0
        for _ in range(15):
            observation, reward, done, info = environment.step(module.LIBERO_DUMMY_ACTION)
            before = np.asarray(environment.sim.get_state().flatten()).copy()
            visual_before = copy.deepcopy(environment.env.get_object("flat_stove_1").object_properties)
            values = goal_values(environment)
            after = np.asarray(environment.sim.get_state().flatten()).copy()
            assert np.array_equal(before, after)
            assert visual_before == environment.env.get_object("flat_stove_1").object_properties
            assert bool(all(values)) == bool(done)
            checked += 1
        result = {"sim_state_unchanged": True, "stove_visual_properties_unchanged": True,
                  "success_signal_consistent": True, "checked_steps": checked,
                  "task_id": 8, "initial_state_sha256": digest_array(initial_state)}
        destination.write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
    finally:
        environment.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--replan-steps", type=int, choices=(1, 5, 10), default=5)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    module = load_evaluator(args.root)
    if args.validate:
        validate_observer(module, args.output)
        return
    recorder = StudyRecorder(args.output, args.replan_steps, 10)
    original_environment = module._get_libero_env
    original_client = module._websocket_client_policy.WebsocketClientPolicy

    def get_environment(task, resolution, seed):
        environment, language = original_environment(task, resolution, seed)
        task_id = recorder.task_counter
        recorder.task_counter += 1
        return RecordingEnvironment(environment, recorder, task_id, language), language

    class RecordingClient(original_client):
        def infer(self, observation):
            started = time.perf_counter()
            result = super().infer(observation)
            recorder.record_request(observation, result, time.perf_counter() - started)
            return result

    module._get_libero_env = get_environment
    module._websocket_client_policy.WebsocketClientPolicy = RecordingClient
    configuration = module.Args(host="127.0.0.1", port=args.port, replan_steps=args.replan_steps,
                                task_suite_name="libero_10", num_trials_per_task=args.trials,
                                video_out_path=str(args.output / "videos"), seed=7)
    logging.basicConfig(level=logging.INFO)
    try:
        module.eval_libero(configuration)
    finally:
        recorder.close()
    assert len(recorder.episode_records) == 10 * args.trials


if __name__ == "__main__":
    main()
