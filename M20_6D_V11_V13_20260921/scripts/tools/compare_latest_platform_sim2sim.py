"""Paired fixed-seed sim2sim comparison for a latest V11 platform checkpoint."""
from pathlib import Path
import datetime
import hashlib
import importlib.util
import json
import sys
import argparse

import torch

ROOT = Path(__file__).resolve().parents[2]
SIM = ROOT.parent / "M20_V11_HighPlatform_50_80cm_rough5cm_resume"
TOOLS = SIM / "scripts/tools"
sys.path.insert(0, str(TOOLS))
import check_sim2sim_motion_quality as quality

OLD = SIM / "sim2sim_artifacts/model_resume8000_10200_20261119_192036"


def load(bundle):
    cfg = quality.contract(bundle / "env.yaml", bundle / "agent.yaml")
    actor, iteration = quality.load_actor(bundle / "checkpoint.pt", cfg)
    return cfg, actor, iteration


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--new-iteration", type=int, default=20200)
    parser.add_argument("--output-name", default=None)
    args = parser.parse_args()
    new_iteration = args.new_iteration
    new_bundle = SIM / "sim2sim_artifacts" / f"model_resume_latest_{new_iteration}_20261120"
    output_name = args.output_name or f"model_comparison_10200_vs_{new_iteration}_20261120"
    out_dir = SIM / "sim2sim_artifacts" / output_name
    torch.set_num_threads(1)
    out_dir.mkdir(parents=True, exist_ok=False)
    loaded = {}
    for label, bundle in (("10200", OLD), (str(new_iteration), new_bundle)):
        cfg, actor, iteration = load(bundle)
        loaded[label] = (cfg, actor, iteration)
        assert iteration == int(label), (label, iteration)
    report = {
        "scope": "Paired fixed-seed sim2sim; 16 cases per model; compare policy behavior, not causal effect of one reward change",
        "conditions": "Same MuJoCo bridge, seed 42 per case, 6 risers x 0.30m, .6/.9mps; stairs 16/18/20cm up/down; platforms 50/60cm; proprio noise off; native 6D noise/hold retained; max 25s; no training",
        "models": [],
        "results": [],
    }
    for label, bundle in (("10200", OLD), (str(new_iteration), new_bundle)):
        cfg, actor, iteration = loaded[label]
        report["models"].append({
            "iteration": iteration, "bundle": str(bundle.resolve()),
            "checkpoint_sha256": sha(bundle / "checkpoint.pt"),
            "env_sha256": sha(bundle / "env.yaml"),
            "agent_sha256": sha(bundle / "agent.yaml"),
        })
        out = out_dir / label
        out.mkdir()
        for height in (.16, .18, .20):
            model, xml, stations = quality.build_arena(cfg, height=height, depth=.30, steps=6, seed=42)
            scene = out / f"scene_{int(height*100)}.xml"
            scene.write_text(xml, encoding="utf-8")
            targets = [s for s in stations if s["terrain"] in ("stairs-up", "stairs-down")]
            if height == .16:
                targets += [s for s in stations if s["terrain"] in ("platform50", "platform60")]
            for station in targets:
                for speed in (.6, .9):
                    result = quality.run(model, cfg, station, actor, speed, out)
                    result["iteration"] = iteration
                    report["results"].append(result)
                    (out_dir / "report.json").write_text(
                        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                    print(json.dumps({k: result[k] for k in (
                        "iteration", "case", "stop", "elapsed_s", "exit_time_s",
                        "first_front_landings", "warning_count",
                    )}), flush=True)
    (out_dir / "provenance.json").write_text(json.dumps({
        "created_local": datetime.datetime.now().astimezone().isoformat(),
        "script": str(Path(__file__).resolve()),
        "evaluator": str((TOOLS / "check_sim2sim_motion_quality.py").resolve()),
        "results": str((out_dir / "report.json").resolve()),
    }, indent=2), encoding="utf-8")
    (ROOT / "artifacts/latest_model_comparison.json").write_text(json.dumps({
        "report": str((out_dir / "report.json").resolve())
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
