"""Check the portable source bundle without starting Isaac Sim or training."""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = ROOT / "source/m20_v11"


def module_path(name):
    path = PACKAGE_ROOT.joinpath(*name.split("."))
    return path.with_suffix(".py") if path.with_suffix(".py").is_file() else path / "__init__.py"


def string_value(node, names):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(string_value(n, names) for n in node.values)
    if isinstance(node, ast.FormattedValue):
        return names[ast.unparse(node.value)]
    raise ValueError(f"Unsupported registration expression: {ast.dump(node)}")


def check(runtime=False, hashes=False):
    errors = []
    files = (sorted((ROOT / "source").rglob("*.py")) + sorted((ROOT / "scripts").rglob("*.py"))
             + sorted((ROOT / "tests").rglob("*.py")))
    trees = {}
    for path in files:
        try:
            tree = ast.parse(path.read_bytes(), filename=str(path), feature_version=(3, 11))
            compile(tree, str(path), "exec")
            trees[path] = tree
        except (SyntaxError, ValueError) as error:
            errors.append(f"{path.relative_to(ROOT)}: {error}")
    for path, tree in trees.items():
        if not path.is_relative_to(PACKAGE_ROOT):
            continue
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    package = ".".join(path.parent.relative_to(PACKAGE_ROOT).parts)
                    names = [importlib.util.resolve_name("." * node.level + (node.module or ""), package)]
                elif node.module:
                    names = [node.module]
            elif isinstance(node, ast.Import):
                names = [item.name for item in node.names]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value.startswith("m20_v11.") and ":" in node.value:
                    names = [node.value.split(":", 1)[0]]
            for name in names:
                if name.startswith("m20_v11") and not module_path(name).is_file():
                    errors.append(f"Missing internal import: {name} in {path.relative_to(ROOT)}")

    tasks = []
    for path, tree in trees.items():
        if path.name != "__init__.py" or not path.is_relative_to(PACKAGE_ROOT / "m20_v11/tasks"):
            continue
        name = ".".join(path.parent.relative_to(PACKAGE_ROOT).parts)
        names = {"__name__": name, "agents.__name__": name + ".agents"}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or ast.unparse(node.func) != "gym.register":
                continue
            keywords = {item.arg: item.value for item in node.keywords}
            task = string_value(keywords["id"], names)
            tasks.append(task)
            points = [string_value(keywords["entry_point"], names)]
            kwargs = keywords.get("kwargs")
            if isinstance(kwargs, ast.Dict):
                points += [string_value(v, names) for k, v in zip(kwargs.keys, kwargs.values)
                           if isinstance(k, ast.Constant) and str(k.value).endswith("entry_point")]
            for point in points:
                if not point.startswith("m20_v11."):
                    continue
                module, symbol = point.split(":", 1)
                target = module_path(module)
                if not target.is_file():
                    errors.append(f"{task}: missing module {module}")
                elif target.name != "__init__.py":
                    target_tree = trees.get(target) or ast.parse(target.read_bytes())
                    definitions = {n.name for n in target_tree.body
                                   if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
                    if symbol not in definitions:
                        errors.append(f"{task}: missing configuration class {point}")
    if len(tasks) != len(set(tasks)):
        errors.append("Duplicate task registrations")

    # Keep this deployment task semantically separate from V11 stair terrain.
    # The 6D riser tuple remains a geometric observation ABI, not a terrain tag.
    platform_cfg_path = PACKAGE_ROOT / "m20_v11/high_platform_env_cfg.py"
    if platform_cfg_path.is_file():
        platform_cfg = platform_cfg_path.read_text(encoding="utf-8")
        required_platform_contract = (
            'terrain_class: str = "high_platform"',
            'sub_terrains={"high_platform": HighPlatformTerrainCfg',
            "self.high_platform.terrain_type_ids = tuple(range(num_columns))",
            "perception.stair_terrain_type_ids = ()",
            "perception.ascending_stair_terrain_type_ids = ()",
            "perception.stair_forward_only_commands = False",
            "self.rewards.world_forward_progress = None",
            "self.rewards.stair_straightness = None",
            "self.rewards.non_wheel_leg_contact = None",
            "self.rewards.non_wheel_leg_scrape = None",
            "self.rewards.wheel_impact = None",
            "self.rewards.bad_orientation_penalty = None",
            "self.rewards.joint_mirror = None",
            "self.rewards.track_ang_vel_z_exp = None",
            "self.rewards.rotation_gait_status = None",
            "self.rewards.rotation_gait_symmetry = None",
        )
        for contract in required_platform_contract:
            if contract not in platform_cfg:
                errors.append(f"High-platform terrain separation contract missing: {contract}")
    else:
        errors.append("High-platform environment configuration missing")

    required = []
    for directory, model in (("M20/usd", "M20"),):
        required += [f"deep_robotics_model/{directory}/{model}.usd"]
        required += [f"deep_robotics_model/{directory}/configuration/{model}_{part}.usd"
                     for part in ("base", "physics", "robot", "sensor")]
    for name in required:
        path = ROOT / name
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"Missing model resource: {name}")
        elif path.read_bytes()[:64].startswith(b"version https://git-lfs.github.com/spec"):
            errors.append(f"Git LFS pointer instead of model data: {name}")

    checked_hashes = 0
    if hashes:
        manifest = ROOT / "SHA256SUMS"
        if not manifest.is_file():
            errors.append("SHA256SUMS missing")
        else:
            for line in manifest.read_text(encoding="utf-8").splitlines():
                digest, name = line.split(maxsplit=1)
                path = (ROOT / name.lstrip("*")).resolve()
                if not path.is_relative_to(ROOT) or not path.is_file():
                    errors.append(f"Missing or unsafe checksum target: {name}")
                elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    errors.append(f"Checksum mismatch: {name}")
                checked_hashes += 1

    runtime_info = None
    if runtime:
        runtime_info = {"python": sys.version, "executable": sys.executable}
        if sys.version_info[:2] != (3, 11):
            errors.append("The target Isaac Sim 5.1 environment must use Python 3.11")
        for name in ("torch", "rsl_rl", "isaaclab", "isaaclab_tasks", "isaaclab_rl", "isaacsim", "trimesh",
                     "toml", "gymnasium", "tensorboard", "tensordict", "onnx", "onnxscript"):
            if importlib.util.find_spec(name) is None:
                errors.append(f"Missing runtime module: {name}")
        try:
            rsl_version = importlib.metadata.version("rsl-rl-lib")
            runtime_info["rsl_rl"] = rsl_version
            if rsl_version != "5.0.1":
                errors.append(f"Expected pinned RSL-RL 5.0.1, found {rsl_version}")
        except importlib.metadata.PackageNotFoundError:
            errors.append("RSL-RL distribution metadata missing")
        if importlib.util.find_spec("torch"):
            import torch
            runtime_info["torch"] = torch.__version__
            runtime_info["cuda_available"] = torch.cuda.is_available()
            if not torch.cuda.is_available():
                errors.append("CUDA unavailable in this Python environment")

    return {"ok": not errors, "python_files_checked": len(files), "registered_tasks": tasks,
            "required_model_files_checked": len(required), "checksums_checked": checked_hashes,
            "runtime": runtime_info, "errors": errors,
            "limitation": "No Isaac Sim initialization, PhysX rollout or GPU PPO update was performed."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", action="store_true", help="Also inspect the active server environment")
    parser.add_argument("--hashes", action="store_true", help="Check the deployment SHA256SUMS")
    args = parser.parse_args()
    result = check(runtime=args.runtime, hashes=args.hashes)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    raise SystemExit(0 if result["ok"] else 1)
