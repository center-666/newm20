"""Resume the B1 width-attribution run with the mild stair-speed/recovery edit."""
import base64
import getpass
import hashlib
import json
import shlex
import time
from pathlib import Path

import paramiko


ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent
BASE = "/mnt/afs2/zxmulu/isaac"
SOURCE_JOB = BASE + "/onepolicy_jobs/stair_attributed_widths_resume59999_to70000_retry1_20261124"
SOURCE_RELEASE = BASE + "/onepolicy_releases/stair_attributed_widths_resume59999_to70000_retry1_20261124"
SOURCE_RUN = SOURCE_JOB + "/logs/rsl_rl/M20-V11-Platform-Foundation/2026-11-24_09-25-03_stair_attributed_widths_resume59999_to70000_retry1_20261124"
SOURCE_CONTAINER = "zxmulu-stair-attributed-retry1-20261124"
NEW_NAME = "stair_attributed_widths_mild_speed_resume_20261124"
NEW_JOB = BASE + "/onepolicy_jobs/" + NEW_NAME
NEW_RELEASE = BASE + "/onepolicy_releases/" + NEW_NAME
TASK = "M20-HighPlatform-V11-Foundation-v0"
TARGET_ITERATION = 70000
NUM_ENVS = 8192
SEED = 42
VIEW = BASE + "/onepolicy_jobs/v11_platform_global4_20261116_203411/tensorboard_view"
FILES = (
    "source/rl_training/rl_training/v11_platform_transition.py",
    "source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/"
    "wheeled/deeprobotics_m20/v11_platform_foundation_env_cfg.py",
)


def connect():
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.connect(
        "10.12.92.139", port=2222, username="root",
        key_filename=str(ROOT.parent.parent / "zhongxin"),
        passphrase=getpass.getpass("SSH key passphrase: "),
        look_for_keys=False, allow_agent=False, timeout=20,
    )
    return client


def remote_json(client, code, timeout=1800):
    encoded = base64.b64encode(code.encode("utf-8")).decode("ascii")
    command = "python3 -c 'import base64;exec(base64.b64decode(\"" + encoded + "\"))'"
    _, stdout, stderr = client.exec_command(command, timeout=timeout)
    output = stdout.read().decode("utf-8", errors="replace")
    error = stderr.read().decode("utf-8", errors="replace")
    status = stdout.channel.recv_exit_status()
    if status:
        raise RuntimeError(output + "\n" + error)
    try:
        return json.loads(output.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise RuntimeError(output + "\n" + error) from exc


def source_payloads():
    return {name: (ROOT / name).read_bytes() for name in FILES}


def stage_and_stop(client, payloads):
    code = f'''from pathlib import Path
import hashlib,json,shutil,subprocess,time,zipfile
base=Path({BASE!r}).resolve();job=Path({SOURCE_JOB!r}).resolve();release=Path({SOURCE_RELEASE!r}).resolve()
new_job=Path({NEW_JOB!r}).resolve();new_release=Path({NEW_RELEASE!r}).resolve()
run=Path({SOURCE_RUN!r}).resolve();cid={SOURCE_CONTAINER!r}
assert job.parent==base/'onepolicy_jobs' and release.parent==base/'onepolicy_releases'
assert job.is_dir() and release.is_dir() and job in run.parents
links=[p for p in release.rglob('*') if p.is_symlink()]
assert [p.relative_to(release).as_posix() for p in links]==['deep_robotics_model'],[str(p) for p in links]
model_link=links[0]
assert model_link.resolve().is_dir() and base in model_link.resolve().parents,model_link.resolve()
info=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
assert str(job/'launch.py') in ' '.join(info['Config'].get('Cmd',[])),info['Config'].get('Cmd')
if new_job.exists() or new_release.exists():
 assert new_job.is_dir() and new_release.is_dir()
 resume=new_job/'logs/rsl_rl/M20-V11-Platform-Foundation/resume_source'
 staged=list(resume.glob('model_*.pt'));assert len(staged)==1,staged
 checkpoint=staged[0];iteration=int(checkpoint.stem.rsplit('_',1)[1])
 with zipfile.ZipFile(checkpoint) as z:assert z.testzip() is None
 size=checkpoint.stat().st_size;sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
 assert not info['State']['Running']
else:
 if info['State']['Running']:
  subprocess.run(['docker','stop','--time','30',cid],check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 info=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
 assert not info['State']['Running']
 models=[]
 for p in run.glob('model_*.pt'):
  try:
   with zipfile.ZipFile(p) as z:
    if z.testzip() is None:models.append((int(p.stem.rsplit('_',1)[1]),p))
  except (zipfile.BadZipFile,ValueError):pass
 assert models,run
 iteration,checkpoint=max(models,key=lambda x:x[0])
 size=checkpoint.stat().st_size;time.sleep(1)
 assert checkpoint.stat().st_size==size and size>1000000
 sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
 assert not new_job.exists() and not new_release.exists()
 shutil.copytree(release,new_release,symlinks=True)
 new_job.mkdir()
 for name in ('source_before','source_snapshot'):(new_job/name).mkdir()
 resume=new_job/'logs/rsl_rl/M20-V11-Platform-Foundation/resume_source'
 resume.mkdir(parents=True)
 target=resume/f'model_{{iteration}}.pt';shutil.copy2(checkpoint,target)
 assert hashlib.sha256(target.read_bytes()).hexdigest()==sha
 (new_job/'runtime_tmp').mkdir()
print(json.dumps(dict(state='SOURCE_STOPPED_AND_SNAPSHOTTED',source_job=str(job),source_run=str(run),
 source_container=cid,checkpoint=str(checkpoint),iteration=iteration,checkpoint_sha256=sha,
 checkpoint_bytes=size,new_job=str(new_job),new_release=str(new_release))))'''
    result = remote_json(client, code)
    sftp = client.open_sftp()
    try:
        manifest = []
        for relative, payload in payloads.items():
            remote_path = NEW_RELEASE + "/" + relative
            backup = NEW_JOB + "/source_before/" + relative.replace("/", "__")
            snapshot = NEW_JOB + "/source_snapshot/" + relative.replace("/", "__")
            try:
                with sftp.open(backup, "rb") as stream:
                    before = stream.read()
            except OSError:
                with sftp.open(remote_path, "rb") as stream:
                    before = stream.read()
                with sftp.open(backup, "wb") as stream:
                    stream.write(before)
            for target, data in ((snapshot, payload),):
                with sftp.open(target, "wb") as stream:
                    stream.write(data)
            temporary = remote_path + ".upload"
            with sftp.open(temporary, "wb") as stream:
                stream.write(payload)
            sftp.posix_rename(temporary, remote_path)
            with sftp.open(remote_path, "rb") as stream:
                if stream.read() != payload:
                    raise IOError("Remote source verification failed for " + relative)
            manifest.append({
                "path": relative,
                "before_sha256": hashlib.sha256(before).hexdigest(),
                "after_sha256": hashlib.sha256(payload).hexdigest(),
            })
    finally:
        sftp.close()
    result["source_manifest"] = manifest
    return result


def smoke_and_launch(client, record):
    iteration = record["iteration"]
    remaining = TARGET_ITERATION - iteration
    if remaining < 1:
        raise RuntimeError(f"Checkpoint {iteration} already meets target {TARGET_ITERATION}")
    record.update(
        run_name=NEW_NAME, release=NEW_RELEASE, resume_iteration=iteration,
        target_iteration=TARGET_ITERATION, remaining_iterations=remaining,
        num_envs=NUM_ENVS, seed=SEED, task=TASK,
        resume_checkpoint=NEW_JOB + f"/logs/rsl_rl/M20-V11-Platform-Foundation/resume_source/model_{iteration}.pt",
    )
    smoke = f'''import os,runpy,sys,json
from pathlib import Path
job=Path({NEW_JOB!r});release=Path({NEW_RELEASE!r})
source=str(release/'source/rl_training');sys.path.insert(0,source)
os.environ['PYTHONPATH']=source+os.pathsep+os.environ.get('PYTHONPATH','')
os.environ['PYTHONUNBUFFERED']='1'
script=release/'scripts/tools/smoke_v11_platform_foundation.py'
sys.argv=[str(script),'--headless','--device','cuda:0','--output',str(job/'smoke.json')]
runpy.run_path(str(script),run_name='__main__')
'''
    launch = f'''import os,sys,runpy,hashlib,json
from pathlib import Path
job=Path({NEW_JOB!r});release=Path({NEW_RELEASE!r});os.chdir(job)
source=str(release/'source/rl_training');sys.path.insert(0,source)
os.environ['PYTHONPATH']=source+os.pathsep+os.environ.get('PYTHONPATH','')
os.environ['PYTHONUNBUFFERED']='1';os.environ['PYTHONDONTWRITEBYTECODE']='1'
checkpoint=job/'logs/rsl_rl/M20-V11-Platform-Foundation/resume_source/model_{iteration}.pt'
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()=={record['checkpoint_sha256']!r}
script=release/'scripts/reinforcement_learning/rsl_rl/train.py';sys.path.insert(0,str(script.parent))
sys.argv=[str(script),'--task',{TASK!r},'--headless','--device','cuda:0','--seed',str({SEED}),
 '--num_envs',str({NUM_ENVS}),'--max_iterations',str({remaining}),'--resume','--load_run','resume_source',
 '--checkpoint',checkpoint.name,'--run_name',{NEW_NAME!r}]
print('VERIFIED_RESUME',json.dumps(dict(checkpoint=str(checkpoint),iteration={iteration},sha256={record['checkpoint_sha256']!r},args=sys.argv)),flush=True)
runpy.run_path(str(script),run_name='__main__')
'''
    sftp = client.open_sftp()
    try:
        for name, content in (("smoke_launch.py", smoke), ("launch.py", launch)):
            with sftp.open(NEW_JOB + "/" + name, "w") as stream:
                stream.write(content)
    finally:
        sftp.close()

    smoke_command = [
        "bash", BASE + "/run_m20_docker_v3.sh", "python", NEW_JOB + "/smoke_launch.py",
    ]
    code = f'''from pathlib import Path
import subprocess,json
job=Path({NEW_JOB!r})
smoke=json.loads((job/'smoke.json').read_text())
assert smoke.get('status')=='PASS' and smoke.get('ppo_updates')==1 and smoke.get('checkpoint_reload')
print(json.dumps(dict(state='ISAAC_SMOKE_PASS',smoke=smoke)))'''
    smoke_check = f'''from pathlib import Path
import subprocess,json
job=Path({NEW_JOB!r});result=job/'smoke.json'
if not result.exists():
 with (job/'smoke.log').open('xb') as log:
  p=subprocess.run({smoke_command!r},cwd=job,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,timeout=1500)
 assert p.returncode==0,(p.returncode,(job/'smoke.log').read_text(errors='replace')[-5000:])
smoke=json.loads(result.read_text())
assert smoke.get('status')=='PASS' and smoke.get('ppo_updates')==1 and smoke.get('checkpoint_reload')
print(json.dumps(dict(state='ISAAC_SMOKE_PASS',smoke=smoke)))'''
    result = remote_json(client, smoke_check, timeout=1600)
    record["smoke_report"] = result["smoke"]

    resume_test = f'''import os,runpy,sys
from pathlib import Path
job=Path({NEW_JOB!r});release=Path({NEW_RELEASE!r});os.chdir(job)
source=str(release/'source/rl_training');sys.path.insert(0,source)
os.environ['PYTHONPATH']=source+os.pathsep+os.environ.get('PYTHONPATH','')
os.environ['PYTHONUNBUFFERED']='1';os.environ['PYTHONDONTWRITEBYTECODE']='1'
script=release/'scripts/reinforcement_learning/rsl_rl/train.py';sys.path.insert(0,str(script.parent))
sys.argv=[str(script),'--task',{TASK!r},'--headless','--device','cuda:0','--seed',str({SEED}),
 '--num_envs','16','--max_iterations','1','--resume','--load_run','resume_source',
 '--checkpoint','model_{iteration}.pt','--run_name','resume_config_smoke']
runpy.run_path(str(script),run_name='__main__')
'''
    sftp = client.open_sftp()
    try:
        with sftp.open(NEW_JOB + "/resume_smoke.py", "w") as stream:
            stream.write(resume_test)
    finally:
        sftp.close()
    resume_command = [
        "bash", BASE + "/run_m20_docker_v3.sh", "python", NEW_JOB + "/resume_smoke.py",
    ]
    code = f'''from pathlib import Path
import subprocess,json,re
job=Path({NEW_JOB!r})
if not (job/'resume_smoke.log').exists():
 with (job/'resume_smoke.log').open('xb') as log:
  p=subprocess.run({resume_command!r},cwd=job,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,timeout=900)
 assert p.returncode==0,(p.returncode,(job/'resume_smoke.log').read_text(errors='replace')[-5000:])
text=(job/'resume_smoke.log').read_text(errors='replace')
assert 'Loading model checkpoint from:' in text,text[-4000:]
assert re.search(r'Learning iteration\\s+{iteration}/',text),text[-4000:]
print(json.dumps(dict(state='RESUME_SMOKE_PASS',checkpoint_iteration={iteration},log_tail=text[-1600:])))'''
    result = remote_json(client, code, timeout=1000)
    record["resume_smoke"] = result

    train_command = ["bash", BASE + "/run_m20_docker_v3.sh", "python", NEW_JOB + "/launch.py"]
    code = f'''from pathlib import Path
import json,subprocess,time,re
job=Path({NEW_JOB!r});cmd={train_command!r}
with (job/'training.log').open('xb') as log:
 process=subprocess.Popen(cmd,cwd=job,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
deadline=time.time()+600;run=None;last=None
while time.time()<deadline:
 text=(job/'training.log').read_text(errors='replace') if (job/'training.log').exists() else ''
 iterations=re.findall(r'Learning iteration\\s+(\\d+)/(\\d+)',text)
 if iterations:
  last=tuple(map(int,iterations[-1]))
  if last[0]>{iteration}:break
 time.sleep(5)
assert last and last[0]>{iteration},(process.poll(),(job/'training.log').read_text(errors='replace')[-6000:])
log_root=job/'logs/rsl_rl/M20-V11-Platform-Foundation';runs=list(log_root.glob('*_{NEW_NAME}'))
assert len(runs)==1,runs
run=runs[0]
view=Path({VIEW!r});view.mkdir(parents=True,exist_ok=True);alias=view/{NEW_NAME!r}
if not alias.exists():alias.symlink_to(run,target_is_directory=True)
else:assert alias.resolve()==run.resolve(),alias
print(json.dumps(dict(state='TRAINING_PROGRESS_VERIFIED',pid=process.pid,run_dir=str(run),
 first_iteration=last[0],target=last[1],tensorboard_alias=str(alias))))'''
    result = remote_json(client, code, timeout=720)
    record.update(result)
    record["state"] = "RUNNING"
    record["tensorboard"] = {"url": "http://127.0.0.1:16006/#scalars", "run_name": NEW_NAME,
                             "alias": result["tensorboard_alias"]}
    return record


def main():
    ART.mkdir(parents=True, exist_ok=True)
    payloads = source_payloads()
    client = connect()
    try:
        record = stage_and_stop(client, payloads)
        record = smoke_and_launch(client, record)
    finally:
        client.close()
    (ART / "deployment.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
