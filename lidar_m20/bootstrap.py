"""Load only the old environment modules, without its RSL-RL 5 task registry."""
from __future__ import annotations

import importlib
import importlib.machinery
from pathlib import Path
import sys
import types

CONFIG_MODULE = "rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20"
DEFAULT_SOURCE = Path(__file__).resolve().parent.parent / "T26_teacher_student/repository/m20/m20_rl_training2"


def load_old_environment(source_root, assets_dir=None):
    root = Path(source_root).expanduser().resolve()
    package_root = root / "source/rl_training/rl_training"
    if not (package_root / "tasks").is_dir():
        raise FileNotFoundError(f"Not an old M20 training project: {root}")
    # Namespace only the registry-bearing ancestors. Regular assets, mdp and
    # environment modules still execute their original implementations.
    parts = CONFIG_MODULE.split(".")
    for length in range(1, len(parts) + 1):
        name = ".".join(parts[:length])
        folder = package_root.joinpath(*parts[1:length])
        if name in sys.modules:
            existing = sys.modules[name]
            if str(folder) not in list(getattr(existing, "__path__", [])):
                raise RuntimeError(f"Conflicting pre-imported package: {name}")
            continue
        module = types.ModuleType(name)
        module.__package__ = name
        module.__path__ = [str(folder)]
        module.__file__ = str(folder / "__init__.py")
        module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
        module.__spec__.submodule_search_locations = module.__path__
        sys.modules[name] = module
        if length > 1:
            setattr(sys.modules[".".join(parts[:length-1])], parts[length-1], module)
    assets = importlib.import_module("rl_training.assets")
    if assets_dir is not None:
        assets.ISAACLAB_ASSETS_DATA_DIR = str(Path(assets_dir).expanduser().resolve())
    return importlib.import_module(f"{CONFIG_MODULE}.perceptive_moe_env_cfg")
