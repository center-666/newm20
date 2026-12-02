# First swing B2 commitment penalty

Adds a one-shot -1.5 cost when the first front-wheel swing, before B1 is completed, crosses the B2 face approach plane while the wheel is airborne, rising, and already above B1. Merely lifting a leg or swinging toward B1 is not penalized. Existing B1 placement/load rewards, B1 success reward and confirmed-bypass cost are unchanged. Full speed and progress rewards remain enabled. No descent or platform terms changed.

The event uses the physical next-riser geometry already locked by strict stair-order tracking and is charged once per episode. It does not change observations or require FL/FR order. Existing B1 completion still requires the native safe clearance, crossing and support checks.

Validation: 114 V11 CPU tests and 3 episode-metric tests passed. The added event tests cover a confirmed swing through B2, B1-only swing, loaded contact and episode one-shot behavior. Isaac smoke passed with one PPO update and checkpoint reload before launch.

Deployment: `stair_first_swing_B2_penalty500_resume11899_20261120_191323`, resumed from the previous placement/load trial's model_11899.pt (SHA256 is in `deployment_record.json`), with 500 updates to label 12399. Runtime config was verified at 11929: B2 penalty -1.5; B1 placement 0.25; B1 load 0.5; B1 completion 2.0; existing bypass -0.75. High-platform and descent terms were left unchanged.

Before/after source snapshots and `changes.patch` are stored here for rollback. The trial is intended to test whether discouraging the first B2-directed swing improves B1 support; it is not yet a validated policy improvement.
