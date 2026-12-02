# Server workspace inventory - 2026-11-19

Scope: /mnt/afs2/zxmulu only. Listed as the user project workspace, not verified OS ownership. Read-only server inspection; no files deleted or modified. Directory bytes reported by SFTP are NOT recursive sizes. Full recursive disk usage timed out and is not reported.

## Directories and files

### /mnt/afs2/zxmulu

```text
directory  isaac
file  m20_training_current_upload.tar.gz
```

### /mnt/afs2/zxmulu/isaac

```text
file  INSTALL_STATUS_M20.md
file  INSTALL_STATUS_M20_DOCKER_20261114.md
directory  IsaacLab-2.3.2
file  README_M20_DOCKER_20261114.md
file  activate_m20_docker_v3.sh
file  activate_m20_project.sh
directory  conda-pkgs
file  constraints-m20-project.txt
directory  docker-runtime
directory  docker-runtime-20261113
directory  docker-runtime-20261114-v3
directory  docker-v1
directory  docker-v2
directory  downloads
directory  envs
file  install_all_no_delete.sh
file  install_lab_after_download.sh
file  install_lab_retry.sh
file  install_lab_retry_v2.sh
file  install_m20_project_v1.sh
file  install_m20_project_v2.sh
file  install_m20_project_v3.sh
directory  isaac-sim-5.1.0
directory  logs
directory  m20_training
directory  onepolicy_jobs
directory  onepolicy_releases
directory  pip-cache
file  requirements-m20-project-validated.lock.txt
file  requirements-m20-project.lock.txt
file  requirements-m20-project.txt
file  retry_python311.sh
file  retry_python311_v2.sh
file  run_m20_docker.sh
file  run_m20_docker_v2.sh
file  run_m20_docker_v3.sh
file  run_m20_python.sh
file  run_m20_python_docker_v3.sh
directory  runtime
directory  tmp
directory  user-home
directory  validation
directory  wheelhouse
```

### /mnt/afs2/zxmulu/isaac/onepolicy_releases

```text
directory  m20_v11_6d_20260921
directory  onepolicy_stairfix_8192_20261116_105629
directory  onepolicy_stairfix_8192_20261116_110019
```

### /mnt/afs2/zxmulu/isaac/validation

```text
file  check_m20_docker_gpu_v1.py
file  check_m20_docker_gpu_v2.py
file  check_m20_docker_gpu_v3.py
file  check_m20_environment.py
file  check_m20_environment_strict_v2.py
file  check_sim_lab.py
file  docker-validation-20261114-final.json
file  m20-docker-Flat-Deeprobotics-M20-v0-20261113-161015-915782.json
file  m20-docker-Flat-Deeprobotics-M20-v0-20261113-161356-847898.json
file  m20-docker-Flat-Deeprobotics-M20-v0-20261113-161549-590710.json
file  m20-docker-Rough-Deeprobotics-M20-v0-20261113-161132-263680.json
file  m20-docker-Rough-Deeprobotics-M20-v0-20261113-161745-130230.json
file  python-check-20261113-132418.json
file  python-check-20261113-132550.json
file  python-check-20261113-161032.json
file  python-check-20261113-161335.json
file  python-check-20261113-161504.json
directory  v11_platform_foundation_20261116
directory  v11_platform_foundation_20261116_160633
directory  v11_platform_foundation_20261116_161354
directory  v11_platform_foundation_20261116_161513
directory  v11_platform_foundation_20261116_161827
directory  v11_platform_foundation_20261116_163123
directory  v11_platform_foundation_20261116_165247
directory  v11_platform_foundation_20261116_165850
directory  v11_platform_foundation_20261116_170258
directory  v11_platform_foundation_20261116_170453
directory  v11_platform_foundation_20261116_171230
directory  v11_platform_foundation_20261116_200213
directory  v11_platform_foundation_20261116_200617
directory  v11_platform_foundation_20261116_200925
directory  v11_platform_foundation_20261117_113812
directory  v11_platform_foundation_20261117_114416
```

### /mnt/afs2/zxmulu/isaac/onepolicy_releases/m20_v11_6d_20260921

```text
file  .gitattributes
file  .gitignore
file  LICENSE
file  LICENSE-robot_lab
file  README.md
file  SHA256SUMS
dir  deep_robotics_model
file  requirements-training.txt
dir  scripts
dir  source
file  source_bundle.tar.gz
```

### /mnt/afs2/zxmulu/isaac/m20_training

```text
dir  .git
file  .gitattributes
file  .gitignore
file  .gitmodules
dir  .vscode
file  CONTRIBUTORS.md
file  LICENSE
file  LICENSE-robot_lab
file  README.md
file  VERSION
dir  deep_robotics_model
dir  docs
file  pyproject.toml
dir  scripts
dir  source
file  tree.txt
```

### /mnt/afs2/zxmulu/isaac/onepolicy_jobs/v11_platform_global4_20261116_203411

```text
file  cleanup.json
dir  credit_assignment_20261117_134929
dir  credit_assignment_20261117_135822
dir  credit_assignment_20261117_140240
file  dashboard_layout.json
dir  fresh_from_zero_reapply_20261118_222356
file  launch.py
dir  logs
dir  outputs
dir  platform_fresh_20261117_190701
dir  platform_fresh_20261117_194852
dir  platform_resume_20261117_185909
file  previous_tensorboard.json
file  recover_console_tensorboard.py
dir  source_fix_20261117
dir  stair_review_20261118_115124
dir  stair_review_reapply_20261118_221326
file  status.json
file  tensorboard.log
dir  tensorboard_view
file  training.log
file  v11_high_platform.py.before
file  v11_high_platform_cfg.py.before
```

### /mnt/afs2/zxmulu/isaac/onepolicy_jobs/stair_platform_resume8000_20261119_153921

```text
file  launch.py
dir  logs
dir  outputs
dir  ppo_smoke
file  previous_training.json
file  retention_completed.json
file  retention_plan.json
dir  retired_tensorboard_views
file  smoke.json
file  smoke.log
file  smoke.pt
dir  source_before
file  source_manifest.json
dir  source_snapshot
file  training.log
file  training_status.json
file  validate.py
```

## Training runs and checkpoint path counts

Counts include nested historical jobs and may include links to retained source checkpoints; they are not unique-model counts or deduplicated storage usage.

```text
{"job": "/mnt/afs2/zxmulu/isaac/onepolicy_jobs/m20_v11_6d_20260921", "models": 276, "model_bytes": 2174340940, "training_logs": [], "documents": []}
RUNS ['/mnt/afs2/zxmulu/isaac/onepolicy_jobs/m20_v11_6d_20260921/training/logs/rsl_rl/M20-V11-Continuous-Landing/2026-11-15_04-25-20_v11_6d_env8192_fresh_30000/params']
{"job": "/mnt/afs2/zxmulu/isaac/onepolicy_jobs/onepolicy_stairfix_8192_20261116_105629", "models": 0, "model_bytes": 0, "training_logs": [], "documents": []}
RUNS []
{"job": "/mnt/afs2/zxmulu/isaac/onepolicy_jobs/onepolicy_stairfix_8192_20261116_110019", "models": 0, "model_bytes": 0, "training_logs": ["training.log"], "documents": ["gamma099_20261116_141137/README.before.md"]}
RUNS []
{"job": "/mnt/afs2/zxmulu/isaac/onepolicy_jobs/stair_platform_resume8000_20261119_153921", "models": 3, "model_bytes": 23772152, "training_logs": ["training.log"], "documents": []}
RUNS ['/mnt/afs2/zxmulu/isaac/onepolicy_jobs/stair_platform_resume8000_20261119_153921/logs/rsl_rl/M20-V11-Platform-Foundation/2026-11-19_07-44-22_stair_platform_resume8000_20261119_153921/params']
{"job": "/mnt/afs2/zxmulu/isaac/onepolicy_jobs/v11_platform_8192_20261118_183507", "models": 0, "model_bytes": 0, "training_logs": ["training.log"], "documents": []}
RUNS []
{"job": "/mnt/afs2/zxmulu/isaac/onepolicy_jobs/v11_platform_8192_20261118_185134", "models": 0, "model_bytes": 0, "training_logs": ["training.log"], "documents": []}
RUNS []
{"job": "/mnt/afs2/zxmulu/isaac/onepolicy_jobs/v11_platform_8192_20261118_185539", "models": 0, "model_bytes": 0, "training_logs": ["training.log"], "documents": []}
RUNS []
{"job": "/mnt/afs2/zxmulu/isaac/onepolicy_jobs/v11_platform_8192_20261118_190410", "models": 0, "model_bytes": 0, "training_logs": [], "documents": []}
RUNS ['/mnt/afs2/zxmulu/isaac/onepolicy_jobs/v11_platform_8192_20261118_190410/logs/rsl_rl/M20-V11-Platform-Foundation/2026-11-18_11-05-34_v11_platform_fresh/params']
{"job": "/mnt/afs2/zxmulu/isaac/onepolicy_jobs/v11_platform_global4_20261116_203411", "models": 70, "model_bytes": 554797425, "training_logs": ["training.log", "fresh_from_zero_reapply_20261118_222356/training.log", "credit_assignment_20261117_140240/training.log", "stair_review_20261118_115124/training.log", "platform_fresh_20261117_190701/training.log", "platform_resume_20261117_185909/training.log", "platform_fresh_20261117_194852/training.log", "credit_assignment_20261117_134929/training.log"], "documents": []}
RUNS ['/mnt/afs2/zxmulu/isaac/onepolicy_jobs/v11_platform_global4_20261116_203411/logs/rsl_rl/M20-V11-Platform-Foundation/2026-11-17_11-08-52_v11_platform_fresh_20261117_190701/params', '/mnt/afs2/zxmulu/isaac/onepolicy_jobs/v11_platform_global4_20261116_203411/logs/rsl_rl/M20-V11-Platform-Foundation/2026-11-17_11-51-15_v11_platform_fresh_20261117_194852/params', '/mnt/afs2/zxmulu/isaac/onepolicy_jobs/v11_platform_global4_20261116_203411/logs/rsl_rl/M20-V11-Platform-Foundation/2026-11-18_04-04-09_v11_stair_review_resume4000_20261118_115124/params', '/mnt/afs2/zxmulu/isaac/onepolicy_jobs/v11_platform_global4_20261116_203411/logs/rsl_rl/M20-V11-Platform-Foundation/2026-11-17_06-05-31_v11_platform_credit_resume_20261117_140240/params', '/mnt/afs2/zxmulu/isaac/onepolicy_jobs/v11_platform_global4_20261116_203411/logs/rsl_rl/M20-V11-Platform-Foundation/2026-11-16_12-36-33_global4_resume/params', '/mnt/afs2/zxmulu/isaac/onepolicy_jobs/v11_platform_global4_20261116_203411/fresh_from_zero_reapply_20261118_222356/logs/rsl_rl/M20-V11-Platform-Foundation/2026-11-18_14-25-40_v11_platform_fresh_reapply_20261118_222356/params']

```