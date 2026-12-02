# V11 Stair Review Reapplied Code Package

This package contains the source files reapplied to the task release used by
`v11_stair_review_resume4000_20261118_115124`, plus the fresh-from-zero launch
wrapper and deployment manifests.

The training task is `M20-HighPlatform-V11-Foundation-v0`. It starts from seed
42 with 8192 environments, 30000 iterations, and `resume=false`. The stair and
post-climb recovery changes are included in the source snapshot. Existing
high-platform progression, reward, network, and terrain parameters were kept.

`task_code/` preserves the release-relative source paths. `deployment/` records
the launch wrapper, smoke result, source manifest, and comparison to the prior
task patch. Training logs and model checkpoints are intentionally excluded.

The Isaac smoke result is an execution/ABI check, not evidence of learned
climbing performance.
