"""Performance-gated terrain sampling for one shared policy."""
import torch
import math

STAIR_HEIGHTS = (.08, .10, .12, .14, .16, .18, .20, .22)
STAIR_DEPTHS = (.25, .30, .35, .40)
PLATFORM_ROW_HEIGHTS = (.30, .30, .40, .40, .50, .50, .60, .70)
# Repeated mesh rows are not additional skills; advance distinct heights.
PLATFORM_ROWS = (0, 2, 4, 6, 7)
PLATFORM_GATE_KEYS = ('platform30', 'platform40', 'platform50', 'platform60', 'platform70')
PLATFORM_HEIGHT_GATES = ((64, .50), (64, .60), (64, .65), (64, .65))
STAIR_SPEED_LIMITS = (.8, 1.2, 1.5)
# Own direction/column (therefore tread depth), height and current speed band.
STAIR_SPEED_GATES = ((.70, .05), (.75, .03))
STAIR_SPEED_MIN_SAMPLES = 64
STAIR_SPEED_EXPOSURE_S = .5
_stair_functions = {}


def register_stair_functions(up, down):
    if up is not ascending_stairs:
        _stair_functions['up'] = up
    if down is not descending_stairs:
        _stair_functions['down'] = down


def _stairs(difficulty, cfg, direction):
    import copy
    if not math.isfinite(float(difficulty)):
        raise ValueError('Invalid stair difficulty')
    index = min(7, max(0, math.floor(float(difficulty) * 8)))
    height = STAIR_HEIGHTS[index]
    cfg = copy.deepcopy(cfg)
    cfg.step_height_range = (height, height)
    return _stair_functions[direction](difficulty, cfg)


def ascending_stairs(difficulty, cfg):
    return _stairs(difficulty, cfg, 'up')


def descending_stairs(difficulty, cfg):
    return _stairs(difficulty, cfg, 'down')

GROUPS = ("flat", "rough", "slope", "stairs", "platform")
DIAGNOSTIC_REWARD_TERMS = (
    "track_lin_vel_xy_exp", "track_ang_vel_z_exp", "lin_vel_z_l2",
    "ang_vel_xy_l2", "flat_orientation_l2", "hipx_joint_pos_penalty",
    "hipy_joint_pos_penalty", "knee_joint_pos_penalty", "joint_pos_limits",
    "action_rate_l2", "action_smooth_l2", "undesired_contacts", "contact_forces",
    "landing_event", "descent_step_complete", "level_recovery", "transition_velocity",
    "high_platform_success", "rear_braced_front_lift", "front_pair_support",
    "rear_lift_after_front_support", "front_pair_clearance", "rear_pair_clearance",
    "front_support_break", "is_terminated", "platform_incomplete_settlement",
)
STAGE_WEIGHTS = (
    (0.15, 0.15, 0.20, 0.50, 0.00),
    (0.15, 0.15, 0.20, 0.50, 0.00),
    (0.15, 0.15, 0.20, 0.50, 0.00),
    (0.15, 0.15, 0.20, 0.50, 0.00),
    (0.25, 0.15, 0.15, 0.45, 0.00),
    (0.25, 0.15, 0.15, 0.35, 0.10),
    (0.20, 0.15, 0.15, 0.35, 0.15),
    (0.20, 0.10, 0.15, 0.35, 0.20),
)
# Maximum starting difficulty by group; promotion never teleports running envs.
STAGE_LEVEL_CAPS = ((0, 1, 0, 0, 0), (0, 2, 1, 0, 0), (0, 3, 2, 1, 0),
                    (0, 4, 3, 3, 0), (0, 7, 7, 7, 0), (0, 7, 7, 7, 0),
                    (0, 7, 7, 7, 2), (0, 7, 7, 7, 7))
# (metric, minimum samples, required rate). Windows contain training episodes.
STAGE_GATES = (
    (("flat", 24, .65),),
    (("flat", 24, .65), ("rough", 24, .50)),
    (("slope", 24, .60), ("stairs08", 24, .55)),
    (("stairs12", 24, .60),),
    (("stairs16", 64, .65),),
    (("platform30", 64, .50),),
    (("platform40", 64, .60),),
)
class TerrainSchedule:
    """Promotion based on recent training episodes, not independent evaluation."""
    def __init__(self, num_envs, device, columns, window=64, min_samples=24, threshold=0.65):
        self.columns = columns
        self.device = device
        self.stage = 0
        self.window = window
        self.min_samples = min_samples
        self.threshold = threshold
        self.outcomes = {key: [] for key in ("flat", "rough", "slope", "stairs08", "stairs12", "stairs16", "platform")}
        self.outcomes.update({key: [] for key in PLATFORM_GATE_KEYS})
        self.platform_frontier = 0
        self.platform_wins = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.platform_losses = torch.zeros_like(self.platform_wins)
        self.platform_streak_rows = torch.full_like(self.platform_wins, -1)
        num_columns = 1 + max(column for values in columns.values() for column in values)
        self.stair_speed_levels = torch.zeros((num_columns, len(STAIR_HEIGHTS)), device=device, dtype=torch.long)
        self._stair_speed_values = torch.tensor(STAIR_SPEED_LIMITS, device=device)
        self.stair_speed_windows = {}
        self.terrain_diagnostics = {}
        self.stair_totals = {}
        self.levels = torch.zeros((num_envs, len(GROUPS)), device=device, dtype=torch.long)
        self.reset_batches_at_stage = 0

    def register_terrain_types(self, names):
        for name in names:
            self.outcomes.setdefault(name, [])
            self.terrain_diagnostics.setdefault(name, {})

    def record_terrain(self, name, outcomes, metrics):
        self.register_terrain_types((name,))
        self.observe(name, outcomes)
        history = self.terrain_diagnostics[name]
        for key, values in metrics.items():
            series = history.setdefault(key, [])
            series.extend(float(value) for value in values)
            history[key] = series[-self.window:]
            if key.startswith("stair_") and key.endswith("_count"):
                totals = self.stair_totals.setdefault(name, {})
                totals[key] = totals.get(key, 0.0) + sum(values)
        if any(key.startswith("stair_") for key in metrics):
            totals = self.stair_totals.setdefault(name, {})
            totals["episodes"] = totals.get("episodes", 0) + len(outcomes)

    def diagnostic_state(self, terrain_types, terrain_levels, terrain_names):
        type_ids = terrain_types.detach()
        levels = terrain_levels.detach()
        result = {
            "stage": float(self.stage),
            "reset_batches_at_stage": float(self.reset_batches_at_stage),
            "mean_terrain_level": float(levels.float().mean().item()),
            "platform_unlocked_height_m": PLATFORM_ROW_HEIGHTS[PLATFORM_ROWS[self.platform_frontier]],
            "platform_active_cap_height_m": PLATFORM_ROW_HEIGHTS[self.platform_cap()],
        }
        for name in dict.fromkeys(terrain_names):
            column_ids = torch.tensor(
                [index for index, terrain_name in enumerate(terrain_names) if terrain_name == name],
                device=type_ids.device, dtype=type_ids.dtype,
            )
            selected = (type_ids[:, None] == column_ids[None, :]).any(dim=1)
            count = int(selected.sum().item())
            prefix = f"type_{name}"
            result[f"{prefix}_env_count"] = float(count)
            result[f"{prefix}_sample_share"] = count / max(1, type_ids.numel())
            result[f"{prefix}_level_mean"] = (
                float(levels[selected].float().mean().item()) if count else 0.0
            )
            # Process/reward/contact metrics are emitted by the independent
            # TrainingDiagnostics logger, never under Curriculum/terrain_levels.
        if self.stage < len(STAGE_GATES):
            for key, min_samples, threshold in STAGE_GATES[self.stage]:
                values = self.outcomes.get(key, [])
                result[f"gate_{key}_samples"] = float(len(values))
                result[f"gate_{key}_success_rate"] = (
                    sum(values) / len(values) if values else 0.0
                )
                result[f"gate_{key}_required_samples"] = float(min_samples)
                result[f"gate_{key}_required_rate"] = float(threshold)
        if self.stage >= 5 and self.platform_frontier < len(PLATFORM_HEIGHT_GATES):
            key = PLATFORM_GATE_KEYS[self.platform_frontier]
            count, threshold = PLATFORM_HEIGHT_GATES[self.platform_frontier]
            values = self.outcomes[key]
            result[f'gate_{key}_samples'] = float(len(values))
            result[f'gate_{key}_success_rate'] = sum(values) / len(values) if values else 0.0
            result[f'gate_{key}_required_samples'] = float(count)
            result[f'gate_{key}_required_rate'] = threshold
        result.update(self.stair_speed_diagnostics())
        return result

    def platform_cap(self):
        return min(PLATFORM_ROWS[self.platform_frontier], STAGE_LEVEL_CAPS[self.stage][-1])

    def stair_speed_limits(self, terrain_types, rows):
        return self._stair_speed_values[self.stair_speed_levels[terrain_types, rows]]

    def observe_stair_speed(self, types, rows, success, collision, episode_caps, probes, exposure_s):
        """Each entered high-command probe is one trial, including early failures.

        Success additionally requires actual filtered high-command exposure.
        A stale lower-speed episode cannot qualify a newly unlocked band.
        """
        vectors = [x.detach().cpu().tolist() for x in
                   (types, rows, success, collision, episode_caps, probes, exposure_s)]
        stair_columns = set(self.columns['stairs'])
        bands = self.stair_speed_levels.detach().cpu().tolist()
        accepted, qualified = [False] * len(vectors[0]), [False] * len(vectors[0])
        for index, (column, row, passed, hit, cap, probe, exposure) in enumerate(zip(*vectors)):
            if column not in stair_columns or not probe:
                continue
            band = bands[column][row]
            if abs(cap - STAIR_SPEED_LIMITS[band]) > 1.e-5:
                continue
            accepted[index] = True
            qualified[index] = bool(passed and exposure + 1.e-6 >= STAIR_SPEED_EXPOSURE_S)
            key = f'{column}:{row}'
            history = self.stair_speed_windows.setdefault(key, [])
            history.append((qualified[index], bool(hit)))
            self.stair_speed_windows[key] = history = history[-STAIR_SPEED_MIN_SAMPLES:]
            if len(history) < STAIR_SPEED_MIN_SAMPLES:
                continue
            rate = sum(value[0] for value in history) / len(history)
            collision_rate = sum(value[1] for value in history) / len(history)
            next_band = band
            if band < len(STAIR_SPEED_GATES):
                minimum_rate, maximum_collision = STAIR_SPEED_GATES[band]
                if rate >= minimum_rate and collision_rate <= maximum_collision:
                    next_band += 1
            if band > 0 and (rate < .40 or collision_rate > .15):
                next_band -= 1
            if next_band != band:
                self.stair_speed_levels[column, row] = next_band
                bands[column][row] = next_band
                self.stair_speed_windows[key] = []
        return {'stair_speed_gate_trial': torch.tensor(accepted, device=self.device),
                'stair_speed_gate_qualified': torch.tensor(qualified, device=self.device)}

    def stair_speed_diagnostics(self):
        result = {}
        bands = self.stair_speed_levels.detach().cpu().tolist()
        for column in self.columns['stairs']:
            for row, height in enumerate(STAIR_HEIGHTS):
                key = f'{column}:{row}'
                band = bands[column][row]
                history = self.stair_speed_windows.get(key, [])
                prefix = f'stair_speed_col{column}_height{round(height*100):02d}cm'
                # Emit active gates only; no fabricated 0% for unseen heights.
                if not history and band == 0:
                    continue
                result[f'{prefix}_max_mps'] = STAIR_SPEED_LIMITS[band]
                result[f'{prefix}_samples'] = float(len(history))
                if history:
                    result[f'{prefix}_qualified_rate'] = sum(x[0] for x in history) / len(history)
                    result[f'{prefix}_collision_rate'] = sum(x[1] for x in history) / len(history)
        return result

    def observe_platform(self, rows, outcomes):
        """Completed episodes enter exact-height windows, never mixed gates."""
        rows = rows.detach().cpu().tolist()
        values = outcomes.detach().cpu().tolist()
        self.observe('platform', values)  # aggregate is diagnostic only
        for index, key in enumerate(PLATFORM_GATE_KEYS):
            height = PLATFORM_ROW_HEIGHTS[PLATFORM_ROWS[index]]
            self.observe(key, [value for row, value in zip(rows, values)
                               if PLATFORM_ROW_HEIGHTS[row] == height])

    def platform_frontier_episodes(self, ids, rows):
        """Easy replay cannot supply a harder personal-level success streak."""
        frontier_rows = self.levels[ids, GROUPS.index('platform')].clamp(max=self.platform_cap())
        heights = torch.tensor(PLATFORM_ROW_HEIGHTS, device=self.device)
        return heights[rows] == heights[frontier_rows]

    def update_platform_levels(self, ids, rows, success, promote_after=2, demote_after=3):
        if min(promote_after, demote_after) < 1:
            raise ValueError('Platform streak lengths must be positive')
        group = GROUPS.index('platform')
        cap = self.platform_cap()
        heights = torch.tensor(PLATFORM_ROW_HEIGHTS, device=self.device)
        canonical = torch.tensor([next(i for i, r in enumerate(PLATFORM_ROWS)
                                      if PLATFORM_ROW_HEIGHTS[r] == h)
                                  for h in PLATFORM_ROW_HEIGHTS], device=self.device)
        personal = self.levels[ids, group].clamp(max=cap)
        context_changed = heights[personal] != heights[self.platform_streak_rows[ids].clamp_min(0)]
        context_changed |= self.platform_streak_rows[ids] < 0
        self.platform_wins[ids] = torch.where(context_changed, 0, self.platform_wins[ids])
        self.platform_losses[ids] = torch.where(context_changed, 0, self.platform_losses[ids])
        self.platform_streak_rows[ids] = personal
        eligible = self.platform_frontier_episodes(ids, rows)
        selected = ids[eligible]
        if not selected.numel():
            return
        success = success[eligible].bool()
        current = canonical[personal[eligible]]
        wins = torch.where(success, self.platform_wins[selected] + 1, 0)
        losses = torch.where(success, 0, self.platform_losses[selected] + 1)
        up, down = wins >= promote_after, losses >= demote_after
        next_index = (current + up.long() - down.long()).clamp(0, PLATFORM_ROWS.index(cap))
        table = torch.tensor(PLATFORM_ROWS, device=self.device)
        self.levels[selected, group] = table[next_index]
        # Do not bank successes at a locked cap for a later instant promotion.
        self.platform_wins[selected] = torch.where(up | down, 0, wins)
        self.platform_losses[selected] = torch.where(up | down, 0, losses)

    def observe(self, key, outcomes):
        if key not in self.outcomes:
            return
        self.outcomes[key].extend(bool(x) for x in outcomes)
        self.outcomes[key] = self.outcomes[key][-self.window:]

    def ready(self, key, min_samples=None, threshold=None):
        values = self.outcomes[key]
        return (len(values) >= (self.min_samples if min_samples is None else min_samples)
                and sum(values) / len(values) >= (self.threshold if threshold is None else threshold))

    def advance(self):
        self.reset_batches_at_stage += 1
        # Unlock at most one distinct height per batch, using its own evidence.
        if self.stage >= 5 and self.platform_frontier < len(PLATFORM_HEIGHT_GATES):
            key = PLATFORM_GATE_KEYS[self.platform_frontier]
            if self.ready(key, *PLATFORM_HEIGHT_GATES[self.platform_frontier]):
                self.platform_frontier += 1
                self.outcomes[PLATFORM_GATE_KEYS[self.platform_frontier]] = []
        if self.stage < len(STAGE_GATES) and all(self.ready(*gate) for gate in STAGE_GATES[self.stage]):
            self.stage += 1
            self.reset_batches_at_stage = 0
            # Fresh evidence is required after each mixture change.
            for key in self.outcomes:
                self.outcomes[key] = []
            for terrain_type in self.terrain_diagnostics.values():
                for key in terrain_type:
                    terrain_type[key] = []
        return self.stage

    def assign(self, ids, terrain):
        weights = torch.tensor(STAGE_WEIGHTS[self.stage], device=self.device)
        groups = torch.multinomial(weights, ids.numel(), replacement=True)
        for group_id, name in enumerate(GROUPS):
            selected = ids[groups == group_id]
            if not selected.numel():
                continue
            options = torch.as_tensor(self.columns[name], device=self.device, dtype=torch.long)
            terrain.terrain_types[selected] = options[torch.randint(len(options), (selected.numel(),), device=self.device)]
            cap = self.platform_cap() if name == 'platform' else STAGE_LEVEL_CAPS[self.stage][group_id]
            levels = self.levels[selected, group_id].clamp(max=cap)
            # Retain 20% easier-level replay without overwriting learned levels.
            replay = torch.rand(selected.numel(), device=self.device) < .20
            easier = (torch.rand(selected.numel(), device=self.device) * (levels + 1)).long()
            terrain.terrain_levels[selected] = torch.where(replay, easier, levels)
            terrain.env_origins[selected] = terrain.terrain_origins[terrain.terrain_levels[selected], terrain.terrain_types[selected]]

    def snapshot(self):
        return {"version": 6, "stage": self.stage, "outcomes": self.outcomes,
                'stair_speed_levels': self.stair_speed_levels.detach().cpu(),
                'stair_speed_windows': self.stair_speed_windows,
                'platform_frontier': self.platform_frontier,
                'platform_wins': self.platform_wins.detach().cpu(),
                'platform_losses': self.platform_losses.detach().cpu(),
                'platform_streak_rows': self.platform_streak_rows.detach().cpu(),
                "reset_batches_at_stage": self.reset_batches_at_stage,
                "levels": self.levels.detach().cpu(),
                "terrain_diagnostics": self.terrain_diagnostics, "stair_totals": self.stair_totals}

    def restore(self, data):
        if data.get('version', 1) not in (1, 2, 3, 4, 5, 6):
            raise ValueError('Unsupported terrain schedule checkpoint')
        stage = int(data["stage"])
        if data.get("version", 1) == 1:
            stage = (0, 1, 4, 5)[stage]
        if not 0 <= stage < len(STAGE_WEIGHTS):
            raise ValueError("Invalid curriculum stage in checkpoint")
        self.stage = stage
        # Aggregate legacy success cannot prove competence at a given height.
        if data.get('version', 1) < 5:
            self.stage = min(self.stage, 5)
        self.platform_frontier = int(data.get('platform_frontier', 0))
        if not 0 <= self.platform_frontier < len(PLATFORM_ROWS):
            raise ValueError('Invalid platform frontier in checkpoint')
        self.reset_batches_at_stage = int(data.get("reset_batches_at_stage", 0))
        if 'stair_speed_levels' in data:
            value = data['stair_speed_levels']
            if tuple(value.shape) != tuple(self.stair_speed_levels.shape) or ((value < 0) | (value > 2)).any():
                raise ValueError('Invalid stair speed table in checkpoint')
            self.stair_speed_levels.copy_(value.to(self.device))
            self.stair_speed_windows = {key: list(values)[-STAIR_SPEED_MIN_SAMPLES:]
                                        for key, values in data.get('stair_speed_windows', {}).items()}
        self.stair_totals = {name: dict(values) for name, values in data.get("stair_totals", {}).items()}
        self.outcomes = {k: list(data["outcomes"].get(k, []))[-self.window:] for k in self.outcomes}
        for name, metrics in data.get("terrain_diagnostics", {}).items():
            self.register_terrain_types((name,))
            self.terrain_diagnostics[name] = {
                key: list(values)[-self.window:] for key, values in metrics.items()
            }
        levels = data["levels"]
        if tuple(levels.shape) == tuple(self.levels.shape):
            self.levels.copy_(levels.to(self.device))
            if data.get('version', 1) < 5:
                self.levels[:, -1] = 0
            for key in ('platform_wins', 'platform_losses', 'platform_streak_rows'):
                if key in data:
                    value = data[key]
                    if tuple(value.shape) != tuple(getattr(self, key).shape):
                        raise ValueError(f'Invalid {key} shape in checkpoint')
                    getattr(self, key).copy_(value.to(self.device))
        # A different num_envs starts per-environment difficulty at zero while
        # retaining the global unlocked stage and evidence.
