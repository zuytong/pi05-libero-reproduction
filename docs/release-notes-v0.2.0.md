# Three policy-seed LIBERO repeats

Adds the complete 6000-episode baseline analysis: the historical seed-0 baseline and 4000 new episodes with policy seeds 1 and 2. The client seed remains 7, each task uses the same 50 initial states, and replan_steps remains 5.

Overall success is 5791/6000 = 96.52%, compared with the fixed upstream reference of 96.85%. Goal averages 96.8% versus the reference 98.0%; the other three suite means differ by at most 0.07 percentage points.

The repository contains logs, summaries, seed proofs, reproducible analysis, and figures. The evidence asset contains all 4000 new videos plus their metadata. Host identity lines are removed from eight server logs with original and packaged hashes retained in the manifest. No model weights or credentials are included.

The accompanying SHA-256 file verifies the archive. Extract the evidence and run analyze_repeats.py with --evidence-root to verify all video hashes. Seed 0 is reused historical evidence, not a newly trained or newly evaluated model in this release.
