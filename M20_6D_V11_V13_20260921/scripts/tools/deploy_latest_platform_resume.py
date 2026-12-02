"""Deploy the current V11 task edits and resume the active run's latest save."""
from __future__ import annotations

import datetime
import getpass
import hashlib
import json
import shlex
import time
from pathlib import Path

import paramiko

ROOT = Path(__file__).resolve().parents[2]
BASE = "/mnt/afs2/zxmulu/isaac"
RELEASE = BASE + "/onepolicy_releases/m20_v11_6d_20260921"
VIEW = BASE + "/onepolicy_jobs/v11_platform_global4_20261116_203411/tensorboard_view"
LATEST = ROOT / "latest_platform_training.json"
STAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_NAME = "stair_platform_resume_latest_" + STAMP
JOB = BASE + "/onepolicy_jobs/" + RUN_NAME
RECORD = ROOT / "platform_resume_latest_" / (RUN_NAME + ".json")

PACKAGE = Path("source/rl_training/rl_training")
FILES = (
    PACKAGE / "v11_high_platform.py",
    PACKAGE / "v11_high_platform_core.py",
    PACKAGE / "v11_high_platform_cfg.py",
    PACKAGE / "v11_platform_transition.py",
    PACKAGE / "v11_platform_training_env.py",
    PACKAGE / "v11_stair_episode_metrics.py",
    PACKAGE / "tasks/manager_based/locomotion/velocity/mdp/v11_continuous.py",
    PACKAGE / "tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/v11_continuous_env_cfg.py",
    PACKAGE / "tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/v11_platform_foundation_env_cfg.py",
    Path("scripts/tools/smoke_v11_platform_foundation.py"),
)


def connect():
    client = paramiko.SSHClient()
    client.load_host_keys(str(Path.home() / ".ssh/known_hosts"))
    client.connect(
        "10.12.92.139", port=2222, username="root",
        key_filename=str(ROOT.parent.parent / "zhongxin"),
        passphrase=getpass.getpass("SSH key passphrase: "),
        look_for_keys=False, allow_agent=False, timeout=20,
    )
    return client


def remote_python(client, source, timeout=180):
    import base64
    encoded = base64.b64encode(source.encode()).decode("ascii")
    command = "python3 -c " + shlex.quote(
        'import base64;exec(base64.b64decode("' + encoded + '"))'
    )
    _, stdout, stderr = client.exec_command(command, timeout=timeout)
    output = stdout.read().decode(errors="replace")
    error = stderr.read().decode(errors="replace")
    status = stdout.channel.recv_exit_status()
    if status:
        raise RuntimeError(f"Remote command failed ({status}):\n{output}\n{error}")
    if output:
        print(output, end="", flush=True)
    if error:
        print(error, end="", flush=True)
    return output


def stage_and_launch(client):
    previous = json.loads(LATEST.read_text(encoding="utf-8"))
    if previous.get("task") != "M20-HighPlatform-V11-Foundation-v0":
        raise RuntimeError("Latest record is not the V11 Foundation task")
    if previous.get("job") != BASE + "/onepolicy_jobs/stair_platform_resume8000_20261119_153921":
        raise RuntimeError("Active job differs from the verified current V11 run")
    if int(previous.get("iterations", 0)) != 30000 or not previous.get("resume"):
        raise RuntimeError("Unexpected current resume target")

    result = remote_python(client, f'''
from pathlib import Path
import glob,hashlib,json,os,subprocess,time
base=Path({(BASE+'/onepolicy_jobs').replace('/onepolicy_jobs','')!r}).resolve()
job=Path({previous['job']!r}).resolve();run=Path({previous['run_dir']!r}).resolve()
assert base in job.parents and job in run.parents and run.is_dir()
assert Path({RELEASE!r}).resolve().is_dir()
cpfiles=[]
for name in glob.glob(str(run/'model_*.pt')):
 stem=Path(name).stem.rsplit('_',1)[-1]
 if stem.isdigit():cpfiles.append((int(stem),Path(name)))
assert cpfiles, 'No saved checkpoint'
iteration,cp=max(cpfiles,key=lambda x:x[0])
size1=cp.stat().st_size;mtime1=cp.stat().st_mtime;time.sleep(.4)
assert cp.stat().st_size==size1 and cp.stat().st_mtime==mtime1 and size1>1000000
digest=hashlib.sha256(cp.read_bytes()).hexdigest()
cid={previous['container']!r}.lstrip('/')
matches=[]
for candidate in subprocess.check_output(['docker','ps','-aq'],text=True).split():
 info=json.loads(subprocess.check_output(['docker','inspect',candidate]))[0]
 if info['Name'].lstrip('/')==cid:matches.append(info)
assert len(matches)==1, (cid,len(matches))
info=matches[0]
assert {previous['job']+'/launch.py'!r} in ' '.join(info['Config'].get('Cmd',[]))
print(json.dumps(dict(source_job=str(job),source_run=str(run),checkpoint=str(cp),iteration=iteration,
 bytes=size1,sha256=digest,container=cid,running=info['State']['Running'],target_iteration=30000)))
''')
    source = json.loads(result.strip().splitlines()[-1])
    if source["iteration"] >= 30000:
        raise RuntimeError("Saved checkpoint already reached the configured target")
    remaining = 30000 - source["iteration"]
    record = dict(
        job=JOB, release=RELEASE, previous=previous, source=source,
        run_name=RUN_NAME, task=previous["task"], num_envs=8192,
        seed=42, resume=True, resume_iteration=source["iteration"],
        target_iteration=30000, remaining_iterations=remaining,
        state="STAGING", started_local=datetime.datetime.now().astimezone().isoformat(),
        files=[],
    )
    if RECORD.exists():
        raise RuntimeError(f"Deployment record already exists: {RECORD}")

    remote_python(client, f'''
from pathlib import Path
base=Path({BASE!r}).resolve();job=Path({JOB!r}).resolve()
assert base in job.parents and not job.exists()
for name in ('source_before','source_snapshot'):(job/name).mkdir(parents=True,exist_ok=False)
(job/'previous_training.json').write_text({json.dumps(previous,indent=2)!r})
(job/'checkpoint_provenance.json').write_text({json.dumps(source,indent=2)!r})
print('NEW_JOB_STAGED',job)
''')

    sftp = client.open_sftp()
    manifest = []
    try:
        for relative in FILES:
            local = ROOT / relative
            data = local.read_bytes()
            compile(data, str(relative), "exec")
            target = RELEASE + "/" + relative.as_posix()
            with sftp.open(target, "rb") as stream:
                before = stream.read()
            name = relative.as_posix().replace("/", "__")
            for path, payload in ((JOB + "/source_before/" + name, before),
                                  (JOB + "/source_snapshot/" + name, data)):
                with sftp.open(path, "wb") as stream:
                    stream.write(payload)
            upload = target + "." + RUN_NAME + ".upload"
            with sftp.open(upload, "wb") as stream:
                stream.write(data)
            sftp.posix_rename(upload, target)
            with sftp.open(target, "rb") as stream:
                uploaded = stream.read()
            digest = hashlib.sha256(data).hexdigest()
            if uploaded != data:
                raise RuntimeError(f"Remote verification failed: {relative}")
            manifest.append(dict(path=relative.as_posix(), sha256=digest,
                                 before_sha256=hashlib.sha256(before).hexdigest(),
                                 changed=before != data))
        record["files"] = manifest
        with sftp.open(JOB + "/source_manifest.json", "w") as stream:
            stream.write(json.dumps(manifest, indent=2))

        smoke_wrapper = f'''import os,sys,runpy
from pathlib import Path
job=Path({JOB!r});release=Path({RELEASE!r});os.chdir(job)
source=str(release/'source/rl_training');sys.path.insert(0,source)
os.environ['PYTHONPATH']=source+os.pathsep+os.environ.get('PYTHONPATH','')
os.environ['PYTHONUNBUFFERED']='1'
script=release/'scripts/tools/smoke_v11_platform_foundation.py'
sys.argv=[str(script),'--headless','--device','cuda:0','--output',str(job/'smoke.json')]
runpy.run_path(str(script),run_name='__main__')
'''
        with sftp.open(JOB + "/validate.py", "w") as stream:
            stream.write(smoke_wrapper)
    finally:
        sftp.close()

    # Stop only the exact active run whose checkpoint was just hashed.
    remote_python(client, f'''
import json,subprocess
cid={source['container']!r}
info=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
assert {previous['job']+'/launch.py'!r} in ' '.join(info['Config'].get('Cmd',[]))
if info['State']['Running']:
 subprocess.run(['docker','stop','--time','30',cid],check=True)
info=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
assert not info['State']['Running']
print('PREVIOUS_RUN_STOPPED',cid)
''')
    record["state"] = "VALIDATING"

    smoke = remote_python(client, f'''
from pathlib import Path
import subprocess
job=Path({JOB!r})
result=subprocess.run(['bash',{BASE+'/run_m20_docker_v3.sh'!r},'python',str(job/'validate.py')],
    cwd=str(job),capture_output=True,text=True,timeout=1500)
(job/'smoke.log').write_text(result.stdout+'\\n'+result.stderr)
if result.returncode:raise RuntimeError((result.stdout+'\\n'+result.stderr)[-12000:])
report=job/'smoke.json'
assert report.is_file()
import json
r=json.loads(report.read_text())
assert r.get('status')=='PASS' and r.get('ppo_updates')==1 and r.get('checkpoint_reload')
print('SMOKE_PASS',json.dumps({{k:r.get(k) for k in ('status','actor_dim','critic_dim','ppo_updates','checkpoint_reload','metrics')}}))
''', timeout=1650)
    record["smoke_status"] = "PASS"
    record["state"] = "SMOKE_PASS"

    sftp = client.open_sftp()
    try:
        launch = f'''import os,sys,runpy,json,hashlib
from pathlib import Path
job=Path({JOB!r});release=Path({RELEASE!r});os.chdir(job)
source=str(release/'source/rl_training');sys.path.insert(0,source)
os.environ['PYTHONPATH']=source+os.pathsep+os.environ.get('PYTHONPATH','')
os.environ['PYTHONUNBUFFERED']='1'
resume=job/'logs/rsl_rl/M20-V11-Platform-Foundation/resume_source'
resume.mkdir(parents=True,exist_ok=True)
checkpoint=resume/'model_{source['iteration']}.pt'
if not checkpoint.exists():checkpoint.symlink_to({source['checkpoint']!r})
assert checkpoint.is_file() and hashlib.sha256(checkpoint.read_bytes()).hexdigest()=={source['sha256']!r}
script=release/'scripts/reinforcement_learning/rsl_rl/train.py';sys.path.insert(0,str(script.parent))
sys.argv=[str(script),'--task',{previous['task']!r},'--headless','--device','cuda:0','--seed','42','--num_envs','8192',
 '--max_iterations','{remaining}','--resume','--load_run','resume_source','--checkpoint','model_{source['iteration']}.pt','--run_name',{RUN_NAME!r}]
print('RESUME_SOURCE',json.dumps(dict(checkpoint=str(checkpoint.resolve()),iteration={source['iteration']},
  sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),args=sys.argv)),flush=True)
runpy.run_path(str(script),run_name='__main__')
'''
        with sftp.open(JOB + "/launch.py", "w") as stream:
            stream.write(launch)
    finally:
        sftp.close()

    remote_python(client, f'''
from pathlib import Path
import subprocess
job=Path({JOB!r})
with (job/'training.log').open('xb') as log:
 p=subprocess.Popen(['bash',{BASE+'/run_m20_docker_v3.sh'!r},'python',str(job/'launch.py')],
  cwd=str(job),stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print('TRAINING_LAUNCH_PID',p.pid)
''')
    record["state"] = "STARTING"

    verify = remote_python(client, f'''
from pathlib import Path
import glob,hashlib,json,os,subprocess,time
job=Path({JOB!r});wait=0
while wait<240:
runs=glob.glob(str(job/'logs/rsl_rl/M20-V11-Platform-Foundation/*')+{RUN_NAME!r})
 log=(job/'training.log').read_text(errors='replace') if (job/'training.log').exists() else ''
 if runs and 'RESUME_SOURCE' in log and 'Loading model checkpoint from:' in log:break
 if 'Traceback (most recent call last)' in log:raise RuntimeError(log[-10000:])
 time.sleep(5);wait+=5
assert runs,log[-10000:]
assert 'model_{source['iteration']}.pt' in log and 'RESUME_SOURCE' in log,log[-10000:]
run=Path(runs[0]);agent=(run/'params/agent.yaml').read_text();env=(run/'params/env.yaml').read_text()
assert 'resume: true' in agent and 'terrain_identity_tracking: true' in env
assert 'transition_descent_leg_distance:' in env and 'enable_stair_skip_event_credit: true' in env
alias=Path({VIEW!r})/{RUN_NAME!r};alias.parent.mkdir(parents=True,exist_ok=True)
if not alias.exists():alias.symlink_to(run,target_is_directory=True)
containers=[]
for cid in subprocess.check_output(['docker','ps','-q'],text=True).split():
 info=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
 if {JOB+'/launch.py'!r} in ' '.join(info['Config'].get('Cmd',[])):containers.append(info['Name'].lstrip('/'))
assert len(containers)==1,containers
print(json.dumps(dict(run_dir=str(run),container=containers[0],tensorboard_alias=str(alias),
 latest_checkpoint=max([int(Path(f).stem.split('_')[-1]) for f in glob.glob(str(run/'model_*.pt'))] or [0]),
 source_checkpoint={source['checkpoint']!r},source_iteration={source['iteration']},remaining_iterations={remaining},target_iteration=30000)))
''', timeout=300)
    data = json.loads(verify.strip().splitlines()[-1])
    record.update(data)
    record["state"] = "RUNNING"
    record["tensorboard"] = dict(url="http://127.0.0.1:16006/#scalars",
                                 run_name=RUN_NAME, logdir_alias=data["tensorboard_alias"])
    record["verified_local"] = datetime.datetime.now().astimezone().isoformat()
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(record, indent=2), encoding="utf-8")
    latest = dict(record)
    latest["checkpoint"] = source["checkpoint"]
    latest["source_root"] = RELEASE + "/source/rl_training"
    tmp = LATEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(latest, indent=2), encoding="utf-8")
    tmp.replace(LATEST)
    print("RESUME_VERIFIED", json.dumps({k:record[k] for k in
          ("run_name","source_iteration","remaining_iterations","target_iteration","container","tensorboard")}))


if __name__ == "__main__":
    client = connect()
    try:
        stage_and_launch(client)
    finally:
        client.close()
