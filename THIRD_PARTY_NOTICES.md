# Third-party sources and attribution

This repository reports inference evaluation with a released model. It does not claim authorship of OpenPI, LIBERO, their algorithms, model weights, simulator assets, or upstream code.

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
