"""Create a reviewable copy of the pinned official LIBERO evaluator."""

import argparse
import ast
from pathlib import Path


def prepare(source: str) -> str:
    replacements = [
        ("import pathlib\n", "import pathlib\nimport time\n"),
        (
            "def eval_libero(args: Args) -> None:\n",
            "def eval_libero(args: Args) -> None:\n    eval_started = time.perf_counter()\n",
        ),
        (
            'pathlib.Path(args.video_out_path) / f"rollout_{task_segment}_{suffix}.mp4",',
            'pathlib.Path(args.video_out_path) / '
            'f"task{task_id:02d}_trial{episode_idx:03d}_{task_segment}_{suffix}.mp4",',
        ),
        (
            'logging.error(f"Caught exception: {e}")\n                    break',
            'logging.error(f"Caught exception: {e}")\n                    raise',
        ),
        (
            '        logging.info(f"Current total success rate: {float(total_successes) / float(total_episodes)}")\n',
            '        logging.info(f"Current total success rate: {float(total_successes) / float(total_episodes)}")\n'
            "        env.close()\n",
        ),
        (
            '    logging.info(f"Total episodes: {total_episodes}")\n',
            '    logging.info(f"Total episodes: {total_episodes}")\n'
            '    logging.info(f"Evaluation elapsed seconds: {time.perf_counter() - eval_started:.3f}")\n',
        ),
    ]
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError("Official source differs from the documented revision; review before patching.")
        source = source.replace(old, new, 1)
    ast.parse(source, feature_version=(3, 8))
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    args = parser.parse_args()
    original = args.repo / "examples" / "libero" / "main.py"
    output = original.with_name("main_recorded.py")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}; inspect the existing evaluator.")
    result = prepare(original.read_text(encoding="utf-8"))
    output.write_text(result, encoding="utf-8")
    print(f"Created {output}")
    print("Changes: unique video names, runtime error propagation, environment cleanup, elapsed time.")


if __name__ == "__main__":
    main()
