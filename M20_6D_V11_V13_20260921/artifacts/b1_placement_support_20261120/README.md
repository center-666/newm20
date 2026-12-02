# B1 placement and load experiment (local only)

Replaces the added clearance/crossing rewards with bounded B1 placement (weight 0.25) and load-confirmation progress (weight 0.5). First B1 completion remains 2; bypass remains -0.75. Full reference motion reward wrappers remain unchanged. Downstairs and high-platform behavior are unchanged.

Placement uses BOTH tread bounds, lateral bounds and the last 8 cm above the B1 surface, with descending wheel motion. Load progress requires an in-tread wheel, bottom height within 4 cm, upward force over 5 N and a predominantly upward force vector. Single-frame contacts do not earn load credit; consecutive frames two and three progress toward the cap. No stopping requirement or wheel speed restriction. Each budget is shared across left/right fronts, monotone, cleared on episode reset, and inactive after first completion/resync. Unknown far boundary fails closed.

A flying wheel that descends close to B1 may earn the small placement credit, but cannot earn load progress without actual sustained force. These are simulation proxies, not a hardware stability certificate. Existing main completion conditions are preserved.

112 full V11 tests plus 3 metrics tests passed before adding one continuous-motion regression; the final 12 targeted credit/transfer tests pass, including 0.8 m/s forward rolling through a 3-frame support confirmation. No Isaac smoke or new training started for this revision. Previous intermediate-chain trial continues separately to its configured endpoint; it is not this revision.

Before files, before/after SHA256 and changes.patch are kept here. Restore only corresponding files from before/ after verifying current hashes. Do not overwrite a running release.

## Deployment

Deployed 2026-11-20, Beijing time. 113 V11 CPU tests and 3 metric tests passed. Isaac 16-env smoke, one PPO update and checkpoint reload passed. Training starts from the full-speed model_11600.pt (SHA256 33058f1b108084a829d86590d54373df02bfdf7670e50fdf516a1db8a1c1e3bd) for exactly 500 updates, endpoint 12100. Runtime verified at iteration 11609; placement/load weights 0.25/0.5, B1 bonus 2, bypass -0.75, linear tracking 5, progress 2. Old intermediate clearance/crossing rewards absent. See deployment_record.json for authoritative status and server paths. Prior models and logs preserved.
