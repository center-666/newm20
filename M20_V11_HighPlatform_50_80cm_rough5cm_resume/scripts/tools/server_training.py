"""Verify a new release, smoke-test in the existing Docker setup, then train.

No installation, deletion, overwrite of an existing release, or GPU eviction.
The Windows upload helper invokes deploy; worker/container are internal modes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import time
import zipfile

BASE = Path("/mnt/afs2/zxmulu/isaac")
LAUNCHER = BASE / "run_m20_docker_v3.sh"
TASK = "M20-OnePolicy-V11-History-v0"
UNIT_TESTS = ("test_one_policy_heading.py", "test_one_policy_curriculum.py",
              "test_one_policy_commands.py", "test_one_policy.py", "test_one_policy_perception.py",
              "test_multi_terrain_guard.py", "test_high_platform.py", "test_server_training.py",
              "test_one_policy_runner_cpu.py", "test_one_policy_stair_repairs.py")


def inside(path, root=BASE):
    path, root = Path(path).resolve(), Path(root).resolve()
    try:
        relative = path.relative_to(root)
    except ValueError:
        raise ValueError(f"Path must remain below {root}: {path}")
    if relative == Path("."):
        raise ValueError(f"Path must remain below {root}: {path}")
    return path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checked_name(name):
    p = PurePosixPath(name)
    if not name or "\\" in name or ":" in name or p.is_absolute() or ".." in p.parts:
        raise ValueError(f"Unsafe archive/manifest member: {name!r}")
    if p.as_posix() != name.rstrip("/") or not p.parts:
        raise ValueError(f"Noncanonical archive/manifest member: {name!r}")
    return p


def verify_manifest(project):
    project = Path(project).resolve()
    manifest = project / "SHA256SUMS"
    expected = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        sha, name = line.split(maxsplit=1)
        name = checked_name(name).as_posix()
        if name in expected or len(sha) != 64:
            raise ValueError("Invalid or duplicate checksum entry")
        expected.add(name)
        target = inside(project / name, project)
        if target.is_symlink() or not target.is_file() or digest(target) != sha:
            raise ValueError(f"Checksum mismatch: {name}")
    actual = {p.relative_to(project).as_posix() for p in project.rglob("*") if p.is_file()}
    if actual != expected | {"SHA256SUMS"}:
        raise ValueError(f"Manifest coverage mismatch: {actual ^ (expected | {'SHA256SUMS'})}")
    return len(expected)


def unpack_release(archive, expected_hash, destination):
    archive, destination = Path(archive), Path(destination)
    if digest(archive) != expected_hash.lower():
        raise ValueError("Uploaded archive SHA256 does not match the local package")
    with zipfile.ZipFile(archive) as bundle:
        names = set()
        for member in bundle.infolist():
            name = checked_name(member.filename).as_posix()
            if name in names or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"Duplicate member or symlink: {name}")
            names.add(name)
        if "SHA256SUMS" not in names or "scripts/tools/server_training.py" not in names:
            raise ValueError("Archive does not contain the expected project root")
        if bundle.testzip() is not None:
            raise ValueError("Archive CRC validation failed")
        destination.mkdir(parents=True, exist_ok=False)
        # Exclusive creates: a retry never overwrites an existing release.
        for member in bundle.infolist():
            target = inside(destination / checked_name(member.filename), destination)
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(member) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
    return verify_manifest(destination)


def check_resources():
    active = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        text=True, timeout=30).strip()
    if active and "No running processes found" not in active:
        raise RuntimeError(f"GPU compute processes already active; no jobs were stopped: {active}")
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=30).strip().splitlines()
    free, utilization = [int(v.strip()) for v in rows[0].split(",")]
    if free < 12000 or utilization > 10:
        raise RuntimeError(f"GPU 0 is not sufficiently idle: {free} MiB free, {utilization}% busy")
    memory = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available_kib = int(memory["MemAvailable"].split()[0])
    disk = shutil.disk_usage(BASE).free
    if available_kib < 32 * 1024**2 or disk < 10 * 1024**3:
        raise RuntimeError("Preflight requires >=32 GiB available RAM and >=10 GiB free disk")
    return {"gpu_free_mib": free, "gpu_utilization_percent": utilization,
            "available_ram_gib": available_kib / 1024**2, "free_disk_gib": disk / 1024**3}


def status(job, state, **extra):
    record = {"state": state, "unix_time": time.time(), **extra}
    # Append-only events retain every state; status.json is this new job's view.
    with (job / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
    (job / "status.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record), flush=True)


def run_check(command, job, name, cwd, env, timeout):
    status(job, "VALIDATING", check=name)
    with (job / (name + ".log")).open("xb") as log:
        subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                       stdin=subprocess.DEVNULL, check=True, timeout=timeout)


def container_main(args):
    project, job = inside(args.project), inside(args.job)
    resume_run = inside(args.resume_run) if args.resume_run is not None else None
    resume_checkpoint = None
    resume_root = None
    if resume_run is not None:
        if not args.resume_checkpoint or Path(args.resume_checkpoint).name != args.resume_checkpoint:
            raise ValueError("Resume checkpoint must be a filename in --resume-run")
        resume_checkpoint = inside(resume_run / args.resume_checkpoint)
        if not resume_checkpoint.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_checkpoint}")
        resume_root = resume_run.parents[3]
        expected_log_root = resume_root / "logs/rsl_rl/m20_one_policy_terrain_history"
        if resume_run.parent != expected_log_root:
            raise ValueError(f"Resume run must be under {expected_log_root}")
    source = str(project / "source/m20_v11")
    env = os.environ.copy()
    env["PYTHONPATH"] = source + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    temporary = job / "runtime_tmp"
    temporary.mkdir(exist_ok=False)
    for key in ("TMPDIR", "TEMP", "TMP"):
        env[key] = str(temporary)
    verify_manifest(project)
    # Fresh subprocesses avoid fake Isaac modules from CPU tests leaking into Sim.
    py = [sys.executable, "-B"]
    run_check(py + [str(project / "scripts/tools/check_source_bundle.py"), "--hashes", "--runtime"],
              job, "runtime", job, env, 180)
    for filename in UNIT_TESTS:
        run_check(py + [str(project / 'tests' / filename)], job, filename[:-3], job, env, 300)
    check_resources()
    run_check(py + [str(project / "scripts/tools/smoke_one_policy.py"), "--headless", "--device", "cuda:0",
                    "--num_envs", "20", "--steps", "32", "--output", str(job / "gpu_smoke")],
              job, "gpu_smoke", job, env, 1800)
    smoke = json.loads((job / "gpu_smoke/result.json").read_text())
    if (smoke.get("status") != "PASS" or smoke.get("actor_dim") != 63
            or smoke.get('critic_dim') != 611):
        raise RuntimeError("Shared-policy GPU smoke did not pass")
    smoke_cwd = job / "production_config_smoke"
    smoke_cwd.mkdir(exist_ok=False)
    train = py + [str(project / "scripts/reinforcement_learning/rsl_rl/train.py"),
                  "--task", TASK, "--headless", "--device", "cuda:0", "--seed", "42"]
    run_check(train + ["--num_envs", "16", "--max_iterations", "2", "--run_name", "production_config_smoke"],
              job, "production_config_smoke", smoke_cwd, env, 1800)
    if not list(smoke_cwd.glob("logs/rsl_rl/*/*/model_*.pt")):
        raise RuntimeError("Production-config smoke exited without a checkpoint")
    run_name = "onepolicy_rough5cm_resume" if resume_run is not None else "onepolicy_reviewed"
    if resume_run is not None:
        resume_args = ["--resume", "--load_run", resume_run.name,
                       "--checkpoint", args.resume_checkpoint]
        run_check(train + resume_args + ["--num_envs", "16", "--max_iterations", "2",
                                         "--run_name", "rough5cm_resume_smoke"],
                  job, "resume_config_smoke", resume_root, env, 1800)
        resume_log = (job / "resume_config_smoke.log").read_text(encoding="utf-8", errors="replace")
        if "Loading model checkpoint from:" not in resume_log:
            raise RuntimeError("Resume smoke did not load the requested checkpoint")
        if "Learning iteration 3900/" not in resume_log:
            raise RuntimeError("Resume smoke did not start at the checkpoint iteration")
    resources = check_resources()
    formal = resume_root if resume_run is not None else job / "training"
    if resume_run is None:
        formal.mkdir(exist_ok=False)
    command = train + ["--num_envs", str(args.num_envs), "--max_iterations", str(args.iterations),
                       "--run_name", run_name]
    if resume_run is not None:
        command += ["--resume", "--load_run", resume_run.name,
                    "--checkpoint", args.resume_checkpoint]
    with (job / "training.log").open("xb") as log:
        process = subprocess.Popen(command, cwd=formal, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT)
        status(job, "TRAINING_STARTING", pid=process.pid, resources=resources,
               task=TASK, num_envs=args.num_envs, iterations=args.iterations,
               resume_from=str(resume_checkpoint) if resume_checkpoint else None,
               run_name=run_name, training_root=str(formal))
        first_checkpoint = None
        while process.poll() is None:
            if first_checkpoint is None:
                checkpoints = sorted(formal.glob(f"logs/rsl_rl/*/*_{run_name}/model_*.pt"))
                if checkpoints and checkpoints[0].stat().st_size > 0:
                    first_checkpoint = str(checkpoints[0])
                    status(job, "TRAINING_CHECKPOINT_OBSERVED", pid=process.pid, checkpoint=first_checkpoint)
            time.sleep(5)
        if process.returncode:
            raise RuntimeError(f"Formal training failed with exit code {process.returncode}; see training.log")
        checkpoints = sorted(formal.glob(f"logs/rsl_rl/*/*_{run_name}/model_*.pt"))
        if not checkpoints:
            raise RuntimeError("Training exited without a checkpoint")
        status(job, "TRAINING_COMPLETED", checkpoint_count=len(checkpoints), output=str(formal))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("deploy", "worker", "container"))
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--project", type=Path)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--resume-run", type=Path)
    parser.add_argument("--resume-checkpoint")
    args = parser.parse_args()
    if args.num_envs < 1 or args.iterations < 1:
        parser.error("Environment and iteration counts must be positive")
    if (args.resume_run is None) != (args.resume_checkpoint is None):
        parser.error("--resume-run and --resume-checkpoint must be supplied together")
    job = inside(args.job)
    if not job.is_dir() or not LAUNCHER.is_file():
        raise RuntimeError("Upload directory or existing Docker v3 launcher is missing")
    if args.mode == "deploy" and (job / "status.json").exists():
        raise RuntimeError("This deployment job has already started; its status has been preserved")
    try:
        if args.mode == "deploy":
            if args.archive is None or args.sha256 is None:
                parser.error("deploy requires --archive and --sha256")
            archive = inside(args.archive, job)
            resources = check_resources()
            release = inside(BASE / "onepolicy_releases" / job.name)
            count = unpack_release(archive, args.sha256, release)
            status(job, "RELEASE_VERIFIED", project=str(release), checksum_entries=count, resources=resources)
            command = [sys.executable, str(Path(__file__).resolve()), "worker", "--job", str(job),
                       "--project", str(release), "--num-envs", str(args.num_envs),
                       "--iterations", str(args.iterations)]
            if args.resume_run is not None:
                command += ["--resume-run", str(inside(args.resume_run)),
                            "--resume-checkpoint", args.resume_checkpoint]
            with (job / "worker.log").open("xb") as log:
                child = subprocess.Popen(command, cwd=job, stdin=subprocess.DEVNULL, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
            (job / "worker.pid").write_text(str(child.pid))
            print(f"BACKGROUND_JOB_REQUESTED pid={child.pid} status={job / 'status.json'}", flush=True)
        elif args.mode == "worker":
            project = inside(args.project)
            command = ["bash", str(LAUNCHER), "python", str(project / "scripts/tools/server_training.py"),
                       "container", "--project", str(project), "--job", str(job),
                       "--num-envs", str(args.num_envs), "--iterations", str(args.iterations)]
            if args.resume_run is not None:
                command += ["--resume-run", str(inside(args.resume_run)),
                            "--resume-checkpoint", args.resume_checkpoint]
            status(job, "CONTAINER_STARTING", project=str(project))
            subprocess.run(command, cwd=job, check=True, stdin=subprocess.DEVNULL)
            record = json.loads((job / "status.json").read_text())
            if record["state"] != "TRAINING_COMPLETED":
                raise RuntimeError("Docker launcher exited before the monitored training completed")
        else:
            container_main(args)
    except Exception as exc:
        status(job, "FAILED", error=str(exc), mode=args.mode)
        raise


if __name__ == "__main__":
    main()
