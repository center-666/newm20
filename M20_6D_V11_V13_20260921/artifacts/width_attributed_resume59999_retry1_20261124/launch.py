import hashlib
import json
import os
import runpy
import sys
from pathlib import Path


job = Path("/mnt/afs2/zxmulu/isaac/onepolicy_jobs/stair_attributed_widths_resume59999_to70000_retry1_20261124")
release = Path("/mnt/afs2/zxmulu/isaac/onepolicy_releases/stair_attributed_widths_resume59999_to70000_retry1_20261124")
source = str(release / "source/rl_training")
checkpoint = job / "logs/rsl_rl/M20-V11-Platform-Foundation/resume_source/model_59999.pt"
expected_sha256 = "3b1d0c9a5106ca86186630094675e1319f2e9fcfb0f7508f417374b90d379145"

os.chdir(job)
sys.path.insert(0, source)
os.environ["PYTHONPATH"] = source + os.pathsep + os.environ.get("PYTHONPATH", "")
os.environ["PYTHONUNBUFFERED"] = "1"

assert checkpoint.is_file(), f"Missing resume checkpoint: {checkpoint}"
actual_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
assert actual_sha256 == expected_sha256, (actual_sha256, expected_sha256)

script = release / "scripts/reinforcement_learning/rsl_rl/train.py"
sys.path.insert(0, str(script.parent))
sys.argv = [
    str(script),
    "--task", "M20-HighPlatform-V11-Foundation-v0",
    "--headless",
    "--device", "cuda:0",
    "--seed", "42",
    "--num_envs", "8192",
    "--max_iterations", "10001",
    "--resume",
    "--load_run", "resume_source",
    "--checkpoint", checkpoint.name,
    "--run_name", "stair_attributed_widths_resume59999_to70000_retry1_20261124",
]

print(json.dumps({
    "job": str(job),
    "release": str(release),
    "checkpoint": str(checkpoint),
    "checkpoint_sha256": actual_sha256,
    "args": sys.argv,
}, sort_keys=True), flush=True)
runpy.run_path(str(script), run_name="__main__")
