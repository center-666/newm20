# B1 placement/load 500-update trial

Source: resume11400 reference checkpoint, 500 PPO updates through label 11899; 8192 environments, seed 42. Full linear/yaw/progress rewards retained. Added bounded B1 in-tread placement progress and debounced upward-load progress.

Final rolling 64-episode ascending-stair windows: first tread hit 0/64; bypass 63/64 (98.44%); first outcome coverage 63/64. B1 placement/load rewards were nonzero but tiny in per-step logs (approximately 0.00006 and 0.00008 at the final iteration), indicating these events remain sparse. The intervention did not visibly change B1 success over this budget.

Downstairs diagnostic at the end: pose evidence coverage 58.9%, envelope pass 51.6%, low body 4.9%, valid four-wheel support 21.7%, confirmed four-wheel support 7.1%, unloaded-follow bad 0.55%. Front-riser collision termination across all environments was 10.5%. These are curriculum-dependent windows, not a paired held-out evaluation.

The trial ended at its configured endpoint; checkpoint model_11899.pt and logs are preserved.
