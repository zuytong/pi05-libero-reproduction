"""Seed the pinned JAX policy before its first inference without editing upstream files."""

import argparse
import datetime
import json
import logging
import os
import pathlib
import runpy
import sys


def set_policy_seed(policy, seed, jax):
    if getattr(policy, "_is_pytorch_model", True) or not hasattr(policy, "_rng"):
        raise RuntimeError("This wrapper requires the pinned JAX policy")
    previous = jax.random.key_data(policy._rng).tolist()
    if previous != [0, 0]:
        raise RuntimeError("Policy random state must still be the default, before any inference")
    policy._rng = jax.random.key(seed)
    data = jax.random.key_data(policy._rng).tolist()
    if data != [0, seed]:
        raise RuntimeError("Unexpected policy key representation")
    policy._metadata = dict(policy.metadata, evaluation_policy_seed=seed)
    return {"policy_seed": seed, "default_key_data_before": previous,
            "key_data_after": data, "inference_calls_before_seed": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=pathlib.Path, required=True)
    parser.add_argument("--policy-seed", type=int, required=True)
    parser.add_argument("--proof", type=pathlib.Path, required=True)
    args, server_args = parser.parse_known_args()
    if not 0 <= args.policy_seed < 2 ** 32:
        raise ValueError("Policy seed must fit an unsigned 32-bit integer")

    import jax
    from openpi.policies import policy_config
    from openpi.serving import websocket_policy_server

    original_factory = policy_config.create_trained_policy
    original_server = websocket_policy_server.WebsocketPolicyServer

    def seeded_factory(*positional, **keywords):
        policy = original_factory(*positional, **keywords)
        proof = set_policy_seed(policy, args.policy_seed, jax)
        proof.update({"pid": os.getpid(), "seeded_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      "listening_host": "127.0.0.1"})
        args.proof.write_text(json.dumps(proof, indent=2), encoding="utf-8")
        logging.info("Policy seeded before first inference: %s", proof)
        return policy

    def local_server(*positional, **keywords):
        keywords["host"] = "127.0.0.1"
        return original_server(*positional, **keywords)

    policy_config.create_trained_policy = seeded_factory
    websocket_policy_server.WebsocketPolicyServer = local_server
    entry = args.root / "scripts/serve_policy.py"
    sys.argv = [str(entry), *server_args]
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
