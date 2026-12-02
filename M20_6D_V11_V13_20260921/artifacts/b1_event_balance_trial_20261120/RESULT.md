# B1 Reward Balance Trial

Trial: 11600 to 11699 (100 PPO updates), initialized from checkpoint `model_11600.pt` of the full-speed/B1-bonus run. Source checkpoint SHA256: `33058f1b108084a829d86590d54373df02bfdf7670e50fdf516a1db8a1c1e3bd`.

Only two event weights changed:

- Verified first-tread support reward: 2 to 4.
- Confirmed first-tread bypass cost: -0.75 to -3.

Linear velocity, yaw tracking, and forward progress remained at the reference/full-speed contract. Downstairs and platform terms were unchanged.

## Result

At iteration 11600, the rolling 64-episode ascending-stair window reported:

- First-tread hit rate: 1/64 (1.56%).
- First-tread bypass rate: 63/64 (98.44%).
- Mean ascending episode duration: 19.65 s.

At iteration 11699:

- First-tread hit rate: 1/64 (1.56%).
- First-tread bypass rate: 61/64 (95.31%).
- First-outcome coverage: 62/64 (96.88%).
- Mean ascending episode duration: 19.61 s.
- Front-riser collision termination rate across all environments: 9.03%, versus 9.71% at the initial read.

The bypass rate fluctuated between 95.31% and 100% during the trial. The hit rate was mostly zero, with sparse 1.56% windows. These are overlapping rolling windows, not independent episodes. There is a small favorable signal, but no reliable evidence that the policy learned B1 support. The trial also did not shorten episodes or increase collision rate.

The task was stopped after iteration 11699. Checkpoint and logs were retained. The result is inconclusive for gait emergence; it only indicates that this 100-update reward change did not produce a clear B1 conversion.
