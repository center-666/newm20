"""Performance-gated terrain sampling for one shared policy."""
import math
import torch

STAIR_HEIGHTS = (0.08, 0.10, 0.12, 0.14, 0.16, 0.19, 0.22)
STAIR_DEPTHS = (0.25, 0.30, 0.35, 0.40)
GROUPS = ("flat", "rough", "slope", "stairs", "platform")
STAGE_WEIGHTS = (
    (0.80, 0.20, 0.00, 0.00, 0.00),
    (0.60, 0.35, 0.05, 0.00, 0.00),
    (0.40, 0.35, 0.20, 0.05, 0.00),
    (0.25, 0.30, 0.20, 0.25, 0.00),
    (0.20, 0.25, 0.15, 0.40, 0.00),
    (0.20, 0.25, 0.15, 0.35, 0.05),
    (0.15, 0.25, 0.15, 0.35, 0.10),
    (0.15, 0.20, 0.15, 0.30, 0.20),
)
# Maximum starting difficulty by group; promotion never teleports running envs.
STAGE_LEVEL_CAPS = ((0, 1, 0, 0, 0), (0, 2, 1, 0, 0), (0, 3, 2, 1, 0),
                    (0, 4, 3, 3, 0), (0, 6, 6, 6, 0), (0, 6, 6, 6, 1),
                    (0, 6, 6, 6, 3), (0, 6, 6, 6, 6))
# (metric, minimum samples, required rate). Windows contain training episodes.
STAGE_GATES = (
    (("flat", 24, .65),),
    (("flat", 24, .65), ("rough", 24, .60)),
    (("slope", 24, .60), ("stairs08", 24, .55)),
    (("stairs12", 24, .60),),
    (("stairs16", 32, .65),),
    (("platform", 24, .50),),
    (("platform", 32, .65),),
)
_stair_functions = {}


def register_stair_functions(up, down):
    for name, func in (("up", up), ("down", down)):
        if func not in (ascending_stairs, descending_stairs):
            _stair_functions[name] = func


def stair_height(difficulty):
    if not math.isfinite(float(difficulty)):
        raise ValueError("Invalid terrain difficulty")
    return STAIR_HEIGHTS[min(len(STAIR_HEIGHTS) - 1, max(0, math.floor(difficulty * len(STAIR_HEIGHTS))))]


def _stairs(difficulty, cfg, direction):
    # Both ends of the range equal the chosen row height, so the mesh
    # generator's interpolation cannot move the 16-cm gate to another height.
    import copy
    cfg = copy.deepcopy(cfg)
    height = stair_height(difficulty)
    cfg.step_height_range = (height, height)
    return _stair_functions[direction](difficulty, cfg)


def ascending_stairs(difficulty, cfg):
    return _stairs(difficulty, cfg, "up")


def descending_stairs(difficulty, cfg):
    return _stairs(difficulty, cfg, "down")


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
        self.levels = torch.zeros((num_envs, len(GROUPS)), device=device, dtype=torch.long)
        self.reset_batches_at_stage = 0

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
        if self.stage < len(STAGE_GATES) and all(self.ready(*gate) for gate in STAGE_GATES[self.stage]):
            self.stage += 1
            self.reset_batches_at_stage = 0
            # Fresh evidence is required after each mixture change.
            for key in self.outcomes:
                self.outcomes[key] = []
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
            levels = self.levels[selected, group_id].clamp(max=STAGE_LEVEL_CAPS[self.stage][group_id])
            # Retain 20% easier-level replay without overwriting learned levels.
            replay = torch.rand(selected.numel(), device=self.device) < .20
            easier = (torch.rand(selected.numel(), device=self.device) * (levels + 1)).long()
            terrain.terrain_levels[selected] = torch.where(replay, easier, levels)
            terrain.env_origins[selected] = terrain.terrain_origins[terrain.terrain_levels[selected], terrain.terrain_types[selected]]

    def snapshot(self):
        return {"version": 2, "stage": self.stage, "outcomes": self.outcomes,
                "reset_batches_at_stage": self.reset_batches_at_stage,
                "levels": self.levels.detach().cpu()}

    def restore(self, data):
        stage = int(data["stage"])
        if data.get("version", 1) == 1:
            stage = (0, 1, 4, 5)[stage]
        if not 0 <= stage < len(STAGE_WEIGHTS):
            raise ValueError("Invalid curriculum stage in checkpoint")
        self.stage = stage
        self.reset_batches_at_stage = int(data.get("reset_batches_at_stage", 0))
        self.outcomes = {k: list(data["outcomes"].get(k, []))[-self.window:] for k in self.outcomes}
        levels = data["levels"]
        if tuple(levels.shape) == tuple(self.levels.shape):
            self.levels.copy_(levels.to(self.device))
        # A different num_envs starts per-environment difficulty at zero while
        # retaining the global unlocked stage and evidence.
