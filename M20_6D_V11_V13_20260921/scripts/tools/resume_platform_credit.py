"""Sync and resume the V11 high-platform credit-assignment run on the server."""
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
JOB = BASE + "/onepolicy_jobs/v11_platform_global4_20261116_203411"
RELEASE = BASE + "/onepolicy_releases/m20_v11_6d_20260921"
OLD_RUN = "2026-11-16_12-36-33_global4_resume"
RUN_DIR = JOB + "/logs/rsl_rl/M20-V11-Platform-Foundation/" + OLD_RUN
CHECKPOINT = "model_4000.pt"
TARGET_ITERATION = 30000
NEW_RUN = "v11_platform_credit_resume_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
PATCH = JOB + "/credit_assignment_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
GAMMA_JOB = BASE + "/onepolicy_jobs/onepolicy_stairfix_8192_20261116_110019"
GAMMA_RUNS = (
    GAMMA_JOB + "/training/logs/rsl_rl/m20_one_policy_v11_actor_critic_context/"
    "2026-11-16_03-04-26_onepolicy_reviewed",
    GAMMA_JOB + "/training/logs/rsl_rl/m20_one_policy_v11_actor_critic_context/"
    "2026-11-16_06-16-31_onepolicy_gamma099_fresh",
)

FILES = (
    "source/rl_training/rl_training/v11_high_platform_core.py",
    "source/rl_training/rl_training/v11_high_platform.py",
    "source/rl_training/rl_training/v11_high_platform_cfg.py",
    "source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/"
    "wheeled/deeprobotics_m20/v11_platform_foundation_env_cfg.py",
    "scripts/tools/test_v11_single_high_platform.py",
    "scripts/tools/smoke_v11_platform_foundation.py",
)


def connect() -> paramiko.SSHClient:
    client = paramiko.SSHClient()
    client.load_host_keys(str(Path.home() / ".ssh/known_hosts"))
    client.connect(
        "10.12.92.139",
        port=2222,
        username="root",
        key_filename=str(ROOT.parent.parent / "zhongxin"),
        passphrase=getpass.getpass("SSH key passphrase: "),
        look_for_keys=False,
        allow_agent=False,
        timeout=20,
    )
    return client


def remote_python(client: paramiko.SSHClient, source: str, timeout: int = 120) -> str:
    import base64

    encoded = base64.b64encode(source.encode("utf-8")).decode("ascii")
    command = "python3 -c 'import base64;exec(base64.b64decode(\"" + encoded + "\"))'"
    _, stdout, stderr = client.exec_command(command, timeout=timeout)
    output = stdout.read().decode("utf-8", errors="replace")
    error = stderr.read().decode("utf-8", errors="replace")
    status = stdout.channel.recv_exit_status()
    if status:
        raise RuntimeError(f"Remote command failed ({status}):\n{output}\n{error}")
    print(output, end="", flush=True)
    return output


def stop_and_prune(client: paramiko.SSHClient) -> None:
    code = f'''
from pathlib import Path
import json,subprocess
base=Path({BASE!r}).resolve()
job=Path({JOB!r}).resolve();run=Path({RUN_DIR!r}).resolve()
assert base in job.parents and job in run.parents
checkpoint=run/{CHECKPOINT!r}
assert checkpoint.is_file() and checkpoint.stat().st_size>1000000, checkpoint
matches=[]
for cid in subprocess.check_output(['docker','ps','-q'],text=True).split():
 d=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
 if {JOB!r} in ' '.join(d['Config'].get('Cmd',[])):
  matches.append((cid,d['Name'].lstrip('/'),d['State']['Running']))
assert len(matches)<=1,matches
if matches and matches[0][2]:
 subprocess.run(['docker','stop','--time','20',matches[0][0]],check=True)
 print('STOPPED_CONTAINER',matches[0][1],matches[0][0])
files=[]
for p in job.rglob('model_*.pt'):
 suffix=p.stem.rsplit('_',1)[-1]
 if not suffix.isdigit(): continue
 iteration=int(suffix)
 if iteration%2000:
  files.append((p,iteration,p.stat().st_size))
for p,_,_ in files:p.unlink()
kept=[]
for p in job.rglob('model_*.pt'):
 suffix=p.stem.rsplit('_',1)[-1]
 if suffix.isdigit():
  iteration=int(suffix)
  assert iteration%2000==0,(p,iteration)
  kept.append(iteration)
assert checkpoint.exists() and 4000 in kept
print('DELETED_NONMULTIPLE_MODELS',len(files),'bytes',sum(x[2] for x in files))
print('KEPT_MULTIPLE_CHECKPOINTS',sorted(kept))
'''
    remote_python(client, code, timeout=180)


def sync_sources(client: paramiko.SSHClient) -> dict:
    sftp = client.open_sftp()
    try:
        sftp.mkdir(PATCH)
        sftp.mkdir(PATCH + "/source_before")
        manifest = []
        for relative in FILES:
            local = ROOT / Path(relative)
            data = local.read_bytes()
            target = RELEASE + "/" + relative
            with sftp.open(target, "rb") as stream:
                before = stream.read()
            backup = PATCH + "/source_before/" + relative.replace("/", "__")
            with sftp.open(backup, "wb") as stream:
                stream.write(before)
            with sftp.open(target, "wb") as stream:
                stream.write(data)
            manifest.append({
                "path": relative,
                "before_sha256": hashlib.sha256(before).hexdigest(),
                "after_sha256": hashlib.sha256(data).hexdigest(),
            })
        record = {
            "job": JOB,
            "release": RELEASE,
            "patch": PATCH,
            "run": OLD_RUN,
            "resume_checkpoint": RUN_DIR + "/" + CHECKPOINT,
            "target_iteration": TARGET_ITERATION,
            "save_interval": 200,
            "files": manifest,
        }
        with sftp.open(PATCH + "/source_manifest.json", "w") as stream:
            stream.write(json.dumps(record, indent=2))
        (ROOT / "platform_credit_resume.json").write_text(
            json.dumps(record, indent=2), encoding="utf-8"
        )
        print(json.dumps(record, indent=2), flush=True)
        return record
    finally:
        sftp.close()


def run_remote_command(client: paramiko.SSHClient, args: list[str], timeout: int = 600) -> str:
    command = shlex.join(args)
    _, stdout, stderr = client.exec_command(command, timeout=timeout)
    output = stdout.read().decode("utf-8", errors="replace")
    error = stderr.read().decode("utf-8", errors="replace")
    status = stdout.channel.recv_exit_status()
    if status:
        raise RuntimeError(f"Remote command failed ({status}):\n{output}\n{error}")
    print(output, end="", flush=True)
    marker="Container: "
    if marker not in output:
        return output
    container=output.split(marker,1)[1].splitlines()[0].strip()
    wait_code=f'''
import subprocess
container={container!r}
status=subprocess.check_output(['docker','wait',container],text=True,timeout={timeout}).strip()
logs=subprocess.run(['docker','logs','--tail','500',container],capture_output=True,text=True)
print('VALIDATION_CONTAINER',container,'exit',status)
print('VALIDATION_LOG',logs.stdout+'\\n'+logs.stderr)
if status!='0':raise SystemExit(int(status) or 1)
'''
    waited=remote_python(client,wait_code,timeout=timeout+60)
    return output+waited


def validate(client: paramiko.SSHClient) -> None:
    helper = BASE + "/run_m20_docker_v3.sh"
    tests=run_remote_command(client, [
        "bash", helper, "python", RELEASE + "/scripts/tools/test_v11_single_high_platform.py",
    ], timeout=300)
    assert "tests in" in tests and "OK" in tests,tests[-8000:]
    wrapper=(
        "import os,sys,runpy\n"
        f"release={RELEASE!r};script=release+'/scripts/tools/smoke_v11_platform_foundation.py'\n"
        "sys.path.insert(0,release+'/source/rl_training')\n"
        f"sys.argv=[script,'--headless','--device','cuda:0','--output',{PATCH+'/smoke.json'!r}]\n"
        "runpy.run_path(script,run_name='__main__')\n"
    )
    sftp=client.open_sftp()
    try:
        with sftp.open(PATCH+"/smoke_launch.py","w") as stream:stream.write(wrapper)
    finally:sftp.close()
    smoke=run_remote_command(client,["bash",helper,"python",PATCH+"/smoke_launch.py"],timeout=900)
    assert '"status": "PASS"' in smoke and "Traceback" not in smoke,smoke[-12000:]


def delete_old_onepolicy_outputs(client: paramiko.SSHClient) -> None:
    code = f'''
from pathlib import Path
import json,shutil,subprocess
base=Path({BASE!r}).resolve();job=Path({GAMMA_JOB!r}).resolve()
assert base in job.parents and job.is_dir()
status=json.loads((job/'status.json').read_text())
assert status.get('gamma_before')==0.995 and status.get('gamma_after')==0.99
container=status.get('active_containers','').split()[0]
if container:
 r=subprocess.run(['docker','inspect','--format','{{{{.State.Status}}}}',container],capture_output=True,text=True)
 assert r.returncode==0 and r.stdout.strip()!='running',(container,r.stdout,r.stderr)
removed=[]
for text in {GAMMA_RUNS!r}:
 p=Path(text).resolve()
 assert job in p.parents and p.name in ('2026-11-16_03-04-26_onepolicy_reviewed','2026-11-16_06-16-31_onepolicy_gamma099_fresh')
 if p.exists():
  size=sum(x.stat().st_size for x in p.rglob('*') if x.is_file())
  shutil.rmtree(p)
  removed.append((str(p),size))
for p in (job/'status.json',job/'gamma099_20261116_141137'/'restart.json',
          job/'gamma099_20261116_141137'/'prior_worker_status.json',
          job/'gamma099_20261116_141137'/'training.log'):
 if p.exists():
  p.unlink();removed.append((str(p),0))
for text in {GAMMA_RUNS!r}:
 assert not Path(text).exists(),text
print('REMOVED_GAMMA_OUTPUTS',json.dumps(removed))
print('KEPT_JOB_RELEASE_AND_SOURCE',job)
'''
    remote_python(client, code, timeout=180)


def launch(client: paramiko.SSHClient) -> dict:
    wrapper = f'''import os,sys,runpy,json,traceback
from pathlib import Path
job=Path({JOB!r});release=Path({RELEASE!r});patch=Path({PATCH!r})
os.chdir(job)
source=str(release/'source/rl_training');sys.path.insert(0,source)
os.environ['PYTHONPATH']=source+os.pathsep+os.environ.get('PYTHONPATH','')
os.environ['PYTHONUNBUFFERED']='1'
script=release/'scripts/reinforcement_learning/rsl_rl/train.py';sys.path.insert(0,str(script.parent))
sys.argv=[str(script),'--task','M20-HighPlatform-V11-Foundation-v0','--headless','--device','cuda:0',
 '--seed','42','--num_envs','8192','--max_iterations','26000','--resume','--load_run',{OLD_RUN!r},
 '--checkpoint',{CHECKPOINT!r},'--run_name',{NEW_RUN!r}]
print('CREDIT_RESUME_ARGS='+json.dumps(sys.argv),flush=True)
try:runpy.run_path(str(script),run_name='__main__')
except BaseException as exc:
 traceback.print_exc();(patch/'exit.json').write_text(json.dumps({{'error':repr(exc)}}));raise
else:(patch/'exit.json').write_text(json.dumps({{'state':'COMPLETED'}}))
'''
    sftp = client.open_sftp()
    try:
        with sftp.open(PATCH + "/launch.py", "w") as stream:
            stream.write(wrapper)
    finally:
        sftp.close()
    code = f'''
from pathlib import Path
import json,subprocess,time
job=Path({JOB!r});patch=Path({PATCH!r});launch=patch/'launch.py'
assert launch.is_file()
run=job/'logs/rsl_rl/M20-V11-Platform-Foundation'/{NEW_RUN!r}
assert not run.exists(),run
with (patch/'training.log').open('xb') as log:
 p=subprocess.Popen(['bash',{BASE+'/run_m20_docker_v3.sh'!r},'python',str(launch)],
   cwd=str(job),stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
record={{'job':str(job),'run':str(run),'checkpoint':{RUN_DIR+'/'+CHECKPOINT!r},'checkpoint_iteration':4000,
 'remaining_iterations':26000,'target_iteration':30000,'save_interval':200,'num_envs':8192,
 'pid':p.pid,'resume':True,'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}}
(patch/'resume.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
'''
    output = remote_python(client, code, timeout=120)
    result = json.loads(output.strip().splitlines()[-1])
    (ROOT / "platform_credit_resume.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def verify_launch(client: paramiko.SSHClient, run: str, patch: str) -> None:
    code = f'''
from pathlib import Path
import json,subprocess,time
job=Path({JOB!r});patch=Path({patch!r});run=Path({run!r})
smoke=json.loads((patch/'smoke.json').read_text())
assert smoke['status']=='PASS',smoke
found=None;logs=''
for attempt in range(120):
 for cid in subprocess.check_output(['docker','ps','-aq'],text=True).split():
  d=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
  cmd=' '.join(d['Config'].get('Cmd',[]))
  if str(patch/'launch.py') in cmd:
   found=(cid,d['Name'].lstrip('/'),d['State']['Status'])
   r=subprocess.run(['docker','logs','--tail','300',cid],capture_output=True,text=True)
   logs=r.stdout+'\\n'+r.stderr
   if 'Loading model checkpoint from:' in logs or d['State']['Status']!='running':break
 if found and ('Loading model checkpoint from:' in logs or found[2]!='running'):break
 time.sleep(5)
print('SMOKE_SUMMARY',json.dumps({{k:smoke.get(k) for k in ('status','actor_dim','critic_dim','height_coverage','ppo_updates')}}))
print('TRAIN_CONTAINER',found)
print('TRAIN_LOG_TAIL',logs[-12000:])
print('RUN_CREATED',run.exists())
assert found is not None, 'Resume container not found'
assert found[2]=='running', ('Resume container exited',logs[-12000:])
assert 'Loading model checkpoint from:' in logs and 'model_4000.pt' in logs,logs[-12000:]
assert 'HIGH_PLATFORM_CURRICULUM_RESET_FOR_HEIGHT_CHANGE' in logs,logs[-12000:]
if run.exists():
 print('RUN_CREATED',run)
else:
 print('RUN_DIR_PENDING',run)
print('RESUME_4000_AND_CURRICULUM_COMPATIBILITY_VERIFIED')
'''
    remote_python(client, code, timeout=150)


def main() -> None:
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify-only',action='store_true')
    parser.add_argument('--inspect-only',action='store_true')
    parser.add_argument('--status-only',action='store_true')
    parser.add_argument('--configure-tb',action='store_true')
    parser.add_argument('--training-report',action='store_true')
    parser.add_argument('--retry-only',action='store_true')
    args=parser.parse_args()
    if args.inspect_only:
        record=json.loads((ROOT/'platform_credit_resume.json').read_text(encoding='utf-8'))
        run=record['run'];tag=run.rsplit('v11_platform_credit_resume_',1)[1]
        patch=JOB+'/credit_assignment_'+tag
        code=f'''
import json,subprocess
from pathlib import Path
patch=Path({patch!r})
for cid in subprocess.check_output(['docker','ps','-aq'],text=True).split():
 d=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
 cmd=' '.join(d['Config'].get('Cmd',[]));name=d['Name'].lstrip('/')
 if '20261117-' in name or str(patch) in cmd:
  out=subprocess.run(['docker','logs','--tail','150',cid],capture_output=True,text=True)
  print('CONTAINER',name,d['State']['Status'],'exit',d['State'].get('ExitCode'),'cmd',cmd)
  print('LOGTAIL',(out.stdout+'\\n'+out.stderr)[-12000:])
print('PATCH_FILES',[(p.name,p.stat().st_size) for p in patch.iterdir() if p.is_file()])
'''
        client=connect()
        try:remote_python(client,code,timeout=180)
        finally:client.close()
        return
    if args.status_only:
        record=json.loads((ROOT/'platform_credit_resume.json').read_text(encoding='utf-8'))
        run=record['run'];tag=run.rsplit('v11_platform_credit_resume_',1)[1]
        patch=JOB+'/credit_assignment_'+tag
        code=f'''
import json,subprocess
from pathlib import Path
patch=Path({patch!r});run=Path({run!r})
with (patch/'resume.json').open() as f:resume=json.load(f)
cid=subprocess.check_output(['docker','ps','-qf','name=zxmulu-m20-python-20261117-060505'],text=True).strip()
assert cid
d=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
logs=subprocess.run(['docker','logs','--tail','120',cid],capture_output=True,text=True)
text=logs.stdout+'\\n'+logs.stderr
print('RESUME_RECORD',json.dumps(resume))
print('CONTAINER',d['Name'].lstrip('/'),d['State']['Status'],d['State'].get('ExitCode'))
print('CHECKPOINT_LOADED',('model_4000.pt' in text and 'Loading model checkpoint from:' in text))
print('CURRICULUM_RESET',('HIGH_PLATFORM_CURRICULUM_RESET_FOR_HEIGHT_CHANGE' in text))
print('RUN_DIR_EXISTS',run.exists())
root=Path({JOB!r})/'logs/rsl_rl/M20-V11-Platform-Foundation'
recent=sorted(root.glob('*/params/agent.yaml'),key=lambda p:p.stat().st_mtime,reverse=True)[:2]
print('RECENT_AGENT_CONFIGS',[(str(p.parent.parent),p.read_text(errors='replace')[:4000]) for p in recent])
models=sorted(root.rglob('model_*.pt'),key=lambda p:p.stat().st_mtime,reverse=True)[:10]
print('RECENT_CHECKPOINTS',[(str(p),p.stat().st_size) for p in models])
job=Path({JOB!r})
print('TB_EVENT_FILES',[(str(p),p.stat().st_size) for p in job.rglob('events.out.tfevents.*') if p.stat().st_size>0][-20:])
print('TB_VIEW_FILES',[(str(p),p.stat().st_size) for p in (job/'tensorboard_view').rglob('*') if p.is_file()][:30])
print('TB_PROCESSES',subprocess.run(['pgrep','-af','tensorboard.main'],capture_output=True,text=True).stdout)
print('TRAIN_LOG_TAIL',text[-3000:])
'''
        client=connect()
        try:remote_python(client,code,timeout=120)
        finally:client.close()
        return
    if args.configure_tb:
        record=json.loads((ROOT/'platform_credit_resume.json').read_text(encoding='utf-8'))
        run_name=Path(record['run']).name;tag=run_name.rsplit('v11_platform_credit_resume_',1)[1]
        patch=JOB+'/credit_assignment_'+tag
        code=f'''
from pathlib import Path
import subprocess,json
job=Path({JOB!r}).resolve();run_name={run_name!r}
view=job/'tensorboard_view';view.mkdir(exist_ok=True)
agents=sorted((job/'logs/rsl_rl/M20-V11-Platform-Foundation').glob('*/params/agent.yaml'),key=lambda p:p.stat().st_mtime,reverse=True)
matches=[p for p in agents if ('run_name: '+run_name) in p.read_text(errors='replace')]
assert matches,matches
run=matches[0].parent.parent.resolve()
assert job in run.parents and run.is_dir(),run
events=list(run.glob('events.out.tfevents.*'))
assert events and sum(p.stat().st_size for p in events)>0,events
links=[p for p in view.iterdir() if p.is_symlink() and p.resolve()==run]
if not links:
 link=view/'high_platform_credit_latest'
 if link.exists() or link.is_symlink():
  assert link.is_symlink() and link.resolve()==run,link
 else:link.symlink_to(run,target_is_directory=True)
print('TENSORBOARD_LOGDIR',view)
print('RUN_LINK',link if not links else links[0],'->',run)
print('EVENTS',[(p.name,p.stat().st_size) for p in events])
print('TB_PROCESS',subprocess.run(['pgrep','-af','tensorboard.main'],capture_output=True,text=True).stdout)
'''
        client=connect()
        try:remote_python(client,code,timeout=120)
        finally:client.close()
        return
    if args.training_report:
        record=json.loads((ROOT/'platform_credit_resume.json').read_text(encoding='utf-8'))
        run_name=Path(record['run']).name;tag=run_name.rsplit('v11_platform_credit_resume_',1)[1]
        patch=JOB+'/credit_assignment_'+tag
        code=f'''
from pathlib import Path
import subprocess,json,glob,os
job=Path({JOB!r});run_name={run_name!r}
root=job/'logs/rsl_rl/M20-V11-Platform-Foundation'
agents=sorted(root.glob('*/params/agent.yaml'),key=lambda p:p.stat().st_mtime,reverse=True)
cfg=next((p for p in agents if ('run_name: '+run_name) in p.read_text(errors='replace')),None)
run=cfg.parent.parent if cfg else None
print('RUN',run)
print('CONFIG',cfg.read_text(errors='replace')[:1800] if cfg else 'MISSING')
if run:
 files=sorted(run.glob('model_*.pt'),key=lambda p:int(p.stem.rsplit('_',1)[-1]) if p.stem.rsplit('_',1)[-1].isdigit() else -1)
 print('CHECKPOINTS',[(p.name,p.stat().st_size,int(p.stat().st_mtime)) for p in files[-12:]])
 event_files=list(run.glob('events.out.tfevents.*'))
 print('EVENT_FILES',[(p.name,p.stat().st_size,int(p.stat().st_mtime)) for p in event_files])
 try:
  from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
  ea=EventAccumulator(str(run),size_guidance={{'scalars':0}});ea.Reload();tags=ea.Tags()['scalars']
  selected=[t for t in tags if t.startswith('HighPlatform/')]
  print('SCALAR_TAG_COUNT',len(tags),'HIGH_TAGS',len(selected))
  for tag in selected:
   vals=ea.Scalars(tag)
   if vals:print('SCALAR',tag,[(x.step,round(x.value,5)) for x in vals[-8:]])
 except Exception as exc:print('EVENT_READ_ERROR',repr(exc))
print('TB_PROCESS',subprocess.run(['pgrep','-af','tensorboard.main'],capture_output=True,text=True).stdout)
for cid in subprocess.check_output(['docker','ps','-q'],text=True).split():
 d=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
 cmd=' '.join(d['Config'].get('Cmd',[]))
 if {JOB!r} in cmd:
  print('CONTAINER',d['Name'].lstrip('/'),d['State']['Status'])
  r=subprocess.run(['docker','logs','--tail','100',cid],capture_output=True,text=True)
  lines=(r.stdout+'\\n'+r.stderr).splitlines()
  print('TRAIN_LOG_TAIL','\\n'.join(lines[-45:]))
'''
        client=connect()
        try:remote_python(client,code,timeout=180)
        finally:client.close()
        return
    if args.verify_only:
        record=json.loads((ROOT/'platform_credit_resume.json').read_text(encoding='utf-8'))
        run=record['run']
        tag=run.rsplit('v11_platform_credit_resume_',1)[1]
        patch=JOB+'/credit_assignment_'+tag
        client=connect()
        try:verify_launch(client,run,patch)
        finally:client.close()
        return
    if args.retry_only:
        previous=json.loads((ROOT/'platform_credit_resume.json').read_text(encoding='utf-8'))
        previous_patch=previous.get('patch',PATCH)
        client=connect()
        try:
            remote_python(client,f'''
import json,subprocess
patch={previous_patch!r}
for cid in subprocess.check_output(['docker','ps','-q'],text=True).split():
 d=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
 if patch in ' '.join(d['Config'].get('Cmd',[])):
  subprocess.run(['docker','stop','--time','20',cid],check=True)
  print('STOPPED_FAILED_RESUME',d['Name'].lstrip('/'))
''',timeout=90)
            sync_sources(client)
            validate(client)
            result=launch(client)
            verify_launch(client,result['run'],PATCH)
            print('RESUME_STARTED',json.dumps(result),flush=True)
        finally:client.close()
        return
    client = connect()
    try:
        stop_and_prune(client)
        sync_sources(client)
        validate(client)
        delete_old_onepolicy_outputs(client)
        result = launch(client)
        verify_launch(client, result["run"], PATCH)
        print("RESUME_STARTED", json.dumps(result), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
