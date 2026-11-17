# Third-party sources and attribution

This repository reports simulation evaluations of a released OpenPI model and LoRA experiments with VGGT feature supervision. OpenPI, LIBERO, VGGT, and Spatial Forcing are credited to their respective authors.

## OpenPI

- Source: https://github.com/Physical-Intelligence/openpi
- Revision: `215abfb217dbac7d5f1273282331b9b1866c0479`
- License: Apache License 2.0; preserved in `licenses/OpenPI-Apache-2.0.txt`.
- The learning notes quote and explain the evaluator, LIBERO policy adapter, inference policy, and action sampler from this revision.
- `scripts/prepare_eval.py` derives a separate evaluator from upstream `examples/libero/main.py`. Changes add unique video filenames, elapsed-time reporting, exception propagation, and environment cleanup. The original action decisions and task success conditions are retained.
- Model weights are downloaded from the upstream source under its applicable terms and are not redistributed here.

## LIBERO

- Source: https://github.com/Lifelong-Robot-Learning/LIBERO
- Revision used by the fixed OpenPI checkout: `f78abd68ee283de9f9be3c8f7e2a9ad60246e95c`
- License: MIT; copyright (c) 2023 Lifelong Robot Learning. Full text is preserved in `licenses/LIBERO-MIT.txt`.
- Task definitions and predicate implementations are quoted or described for analysis. Simulator-rendered videos document evaluation runs; they do not imply ownership of the underlying task assets.

## Project additions

Copyright (c) 2026 zuytong. Reproduction utilities, analysis, project documentation, and generated evaluation figures are provided under Apache-2.0, subject to retained upstream attribution and license terms for quoted or derived material. See `LICENSE`.

No paper PDFs, translated full papers, full upstream checkout, model weights, SSH credentials, or server backups are included in this repository.

## VGGT experiments

- VGGT is obtained from [Meta's upstream repository](https://github.com/facebookresearch/vggt) at revision `a288dd0`. The [VGGT-1B weights](https://huggingface.co/facebook/VGGT-1B) are downloaded from their original distribution.
- The auxiliary feature supervision design follows [Spatial Forcing](https://arxiv.org/abs/2510.12276). The JAX integration here patches the pinned OpenPI source locally and uses OpenPI's evaluator utilities.
- The LoRA experiments use selected trajectories from the [Physical Intelligence LIBERO conversion](https://huggingface.co/datasets/physical-intelligence/libero). The repository stores manifests, evaluation records, and selected simulation videos.
