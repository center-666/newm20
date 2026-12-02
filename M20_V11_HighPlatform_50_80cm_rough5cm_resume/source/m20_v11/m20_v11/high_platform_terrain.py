"""Isaac terrain adapter for the 50--80 cm vertical platform."""
from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.utils import configclass

from .high_platform_geometry import HEIGHT_LEVELS, single_high_platform


@configclass
class HighPlatformTerrainCfg(SubTerrainBaseCfg):
    function = single_high_platform
    height_levels: tuple[float, ...] = HEIGHT_LEVELS
    face_x: float = 3.0
    approach_distance: float = 1.25
    back_margin: float = 0.50
