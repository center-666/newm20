"""Deploy the B1-transfer and stair-exit reward fix, then resume 2k updates."""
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
SOURCE_JOB = BASE + "/onepolicy_jobs/stair_attributed_widths_mild_speed_resume_20261124"
SOURCE_RELEASE = BASE + "/onepolicy_releases/stair_attributed_widths_mild_speed_resume_20261124"
SOURCE_RUN = SOURCE_JOB + "/logs/rsl_rl/M20-V11-Platform-Foundation/2026-11-24_12-44-55_stair_attributed_widths_mild_speed_resume_20261124"
NEW_NAME = "stair_ascent_transfer_resume69999_to72000_20261125"
NEW_JOB = BASE + "/onepolicy_jobs/" + NEW_NAME
NEW_RELEASE = BASE + "/onepolicy_releases/" + NEW_NAME
SOURCE_CONTAINER = "zxmulu-m20-python-20261124-124428-455182"
TASK = "M20-HighPlatform-V11-Foundation-v0"
RESUME_ITERATION = 69999
TARGET_ITERATION = 72000
UPDATES = TARGET_ITERATION - RESUME_ITERATION
NUM_ENVS = 8192
SEED = 42
VIEW = BASE + "/onepolicy_jobs/v11_platform_global4_20261116_203411/tensorboard_view"
FILES = (
    "source/rl_training/rl_training/v11_platform_transition.py",
    "source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/"
    "wheeled/deeprobotics_m20/v11_platform_foundation_env_cfg.py",
    "scripts/tools/smoke_v11_platform_foundation.py",
    "scripts/tools/test_v11_platform_transition.py",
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
    if stdout.channel.recv_exit_status():
        raise RuntimeError(output + "\n" + error)
    try:
        return json.loads(output.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise RuntimeError(output + "\n" + error) from exc


def local_sources():
    payloads = {name: (ROOT / name).read_bytes() for name in FILES}
    for name, data in payloads.items():
        compile(data, name, "exec")
    return payloads


def stage(client, payloads):
    code = f'''from pathlib import Path
import hashlib,json,shutil,subprocess,zipfile
base=Path({BASE!r}).resolve();job=Path({SOURCE_JOB!r}).resolve();release=Path({SOURCE_RELEASE!r}).resolve()
source_run=Path({SOURCE_RUN!r}).resolve();new_job=Path({NEW_JOB!r}).resolve();new_release=Path({NEW_RELEASE!r}).resolve()
assert job.parent==base/'onepolicy_jobs' and release.parent==base/'onepolicy_releases'
assert job in source_run.parents and source_run.is_dir() and release.is_dir()
assert not new_job.exists() and not new_release.exists()
container=json.loads(subprocess.check_output(['docker','inspect',{SOURCE_CONTAINER!r}]))[0]
assert not container['State']['Running'],container['State']
assert str(job/'launch.py') in ' '.join(container['Config'].get('Cmd',[]))
checkpoint=source_run/'model_{RESUME_ITERATION}.pt'
assert checkpoint.is_file() and checkpoint.stat().st_size>1000000
with zipfile.ZipFile(checkpoint) as z:assert z.testzip() is None
sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
log=(job/'training.log').read_text(errors='replace')
assert 'Learning iteration 69999/70000' in log,log[-2000:]
links=[p for p in release.rglob('*') if p.is_symlink()]
assert [p.relative_to(release).as_posix() for p in links]==['deep_robotics_model'],[str(p) for p in links]
assert links[0].resolve().is_dir() and base in links[0].resolve().parents
shutil.copytree(release,new_release,symlinks=True)
new_job.mkdir()
for d in ('source_before','source_snapshot'):(new_job/d).mkdir()
resume=new_job/'logs/rsl_rl/M20-V11-Platform-Foundation/resume_source';resume.mkdir(parents=True)
target=resume/checkpoint.name;shutil.copy2(checkpoint,target)
assert hashlib.sha256(target.read_bytes()).hexdigest()==sha
print(json.dumps(dict(checkpoint=str(checkpoint),sha256=sha,bytes=checkpoint.stat().st_size,
 new_job=str(new_job),new_release=str(new_release),resume=str(target))))'''
    result = remote_json(client, code)
    sftp = client.open_sftp()
    try:
        manifest = []
        for relative, payload in payloads.items():
            remote_path = NEW_RELEASE + "/" + relative
            with sftp.open(remote_path, "rb") as stream:
                before = stream.read()
            short = relative.replace("/", "__")
            for directory, data in (("source_before", before), ("source_snapshot", payload)):
                with sftp.open(NEW_JOB + "/" + directory + "/" + short, "wb") as stream:
                    stream.write(data)
            temp_path = remote_path + ".upload"
            with sftp.open(temp_path, "wb") as stream:
                stream.write(payload)
            sftp.posix_rename(temp_path, remote_path)
            with sftp.open(remote_path, "rb") as stream:
                if stream.read() != payload:
                    raise IOError("Source verification failed for " + relative)
            manifest.append({
                "path": relative,
                "before_sha256": hashlib.sha256(before).hexdigest(),
                "after_sha256": hashlib.sha256(payload).hexdigest(),
            })
    finally:
        sftp.close()
    result["source_manifest"] = manifest
    return result


def launch_smokes_and_training(client, record):
    smoke_launcher = f'''import os,runpy,sys
from pathlib import Path
job=Path({NEW_JOB!r});release=Path({NEW_RELEASE!r});source=str(release/'source/rl_training')
sys.path.insert(0,source);os.environ['PYTHONPATH']=source+os.pathsep+os.environ.get('PYTHONPATH','')
os.environ['PYTHONUNBUFFERED']='1';script=release/'scripts/tools/smoke_v11_platform_foundation.py'
sys.argv=[str(script),'--headless','--device','cuda:0','--output',str(job/'smoke.json')]
runpy.run_path(str(script),run_name='__main__')
'''
    resume_launcher = f'''import os,runpy,sys
from pathlib import Path
job=Path({NEW_JOB!r});release=Path({NEW_RELEASE!r});os.chdir(job)
source=str(release/'source/rl_training');sys.path.insert(0,source)
os.environ['PYTHONPATH']=source+os.pathsep+os.environ.get('PYTHONPATH','')
os.environ['PYTHONUNBUFFERED']='1';os.environ['PYTHONDONTWRITEBYTECODE']='1'
script=release/'scripts/reinforcement_learning/rsl_rl/train.py';sys.path.insert(0,str(script.parent))
sys.argv=[str(script),'--task',{TASK!r},'--headless','--device','cuda:0','--seed',str({SEED}),
 '--num_envs','16','--max_iterations','1','--resume','--load_run','resume_source',
 '--checkpoint','model_{RESUME_ITERATION}.pt','--run_name','resume_config_smoke']
runpy.run_path(str(script),run_name='__main__')
'''
    launch = f'''import os,runpy,sys,hashlib,json
from pathlib import Path
job=Path({NEW_JOB!r});release=Path({NEW_RELEASE!r});os.chdir(job)
source=str(release/'source/rl_training');sys.path.insert(0,source)
os.environ['PYTHONPATH']=source+os.pathsep+os.environ.get('PYTHONPATH','')
os.environ['PYTHONUNBUFFERED']='1';os.environ['PYTHONDONTWRITEBYTECODE']='1'
checkpoint=job/'logs/rsl_rl/M20-V11-Platform-Foundation/resume_source/model_{RESUME_ITERATION}.pt'
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()=={record['sha256']!r}
script=release/'scripts/reinforcement_learning/rsl_rl/train.py';sys.path.insert(0,str(script.parent))
sys.argv=[str(script),'--task',{TASK!r},'--headless','--device','cuda:0','--seed',str({SEED}),
 '--num_envs',str({NUM_ENVS}),'--max_iterations',str({UPDATES}),'--resume','--load_run','resume_source',
 '--checkpoint',checkpoint.name,'--run_name',{NEW_NAME!r}]
print('VERIFIED_RESUME',json.dumps(dict(checkpoint=str(checkpoint),iteration={RESUME_ITERATION},args=sys.argv)),flush=True)
runpy.run_path(str(script),run_name='__main__')
'''
    sftp = client.open_sftp()
    try:
        for name, data in (("smoke_launch.py", smoke_launcher), ("resume_smoke.py", resume_launcher), ("launch.py", launch)):
            with sftp.open(NEW_JOB + "/" + name, "w") as stream:
                stream.write(data)
    finally:
        sftp.close()
    helper = BASE + "/run_m20_docker_v3.sh"
    smoke_command = ["bash", helper, "python", NEW_JOB + "/smoke_launch.py"]
    code = f'''from pathlib import Path
import json,subprocess
job=Path({NEW_JOB!r});cmd={smoke_command!r}
with (job/'smoke.log').open('xb') as log:
 p=subprocess.run(cmd,cwd=job,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,timeout=1500)
assert p.returncode==0,(p.returncode,(job/'smoke.log').read_text(errors='replace')[-6000:])
report=json.loads((job/'smoke.json').read_text())
assert report.get('status')=='PASS' and report.get('actor_dim')==63 and report.get('critic_dim')==568
print(json.dumps(dict(status='SMOKE_PASS',ppo_updates=report.get('ppo_updates'),critic_dim=report.get('critic_dim'))))'''
    record["smoke"] = remote_json(client, code, timeout=1600)
    resume_command = ["bash", helper, "python", NEW_JOB + "/resume_smoke.py"]
    code = f'''from pathlib import Path
import json,re,subprocess
job=Path({NEW_JOB!r});cmd={resume_command!r}
with (job/'resume_smoke.log').open('xb') as log:
 p=subprocess.run(cmd,cwd=job,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,timeout=1200)
text=(job/'resume_smoke.log').read_text(errors='replace')
assert p.returncode==0,(p.returncode,text[-6000:])
assert 'Loading model checkpoint from:' in text,text[-4000:]
assert re.search(r'Learning iteration\\s+69999/',text),text[-4000:]
print(json.dumps(dict(status='RESUME_SMOKE_PASS',checkpoint_iteration={RESUME_ITERATION})))'''
    record["resume_smoke"] = remote_json(client, code, timeout=1300)
    train_command = ["bash", helper, "python", NEW_JOB + "/launch.py"]
    code = f'''from pathlib import Path
import json,re,subprocess,time
job=Path({NEW_JOB!r});cmd={train_command!r}
with (job/'training.log').open('xb') as log:
 p=subprocess.Popen(cmd,cwd=job,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
deadline=time.time()+900;last=None
while time.time()<deadline:
 text=(job/'training.log').read_text(errors='replace') if (job/'training.log').exists() else ''
 hits=re.findall(r'Learning iteration\\s+(\\d+)/(\\d+)',text)
 if hits:
  last=tuple(map(int,hits[-1]))
  if last[0]>={RESUME_ITERATION+1}:break
 time.sleep(5)
assert last and last[0]>={RESUME_ITERATION+1},(p.poll(),(job/'training.log').read_text(errors='replace')[-6000:])
run_dir=job/'logs/rsl_rl/M20-V11-Platform-Foundation';runs=list(run_dir.glob('*_{NEW_NAME}'));assert len(runs)==1,runs
run=runs[0];view=Path({VIEW!r});view.mkdir(parents=True,exist_ok=True);alias=view/{NEW_NAME!r}
if not alias.exists():alias.symlink_to(run,target_is_directory=True)
else:assert alias.resolve()==run.resolve()
print(json.dumps(dict(status='TRAINING_RUNNING',pid=p.pid,iteration=last[0],target=last[1],run_dir=str(run),tensorboard_alias=str(alias))))'''
    record.update(remote_json(client, code, timeout=1000))
    record.update(
        state="RUNNING", run_name=NEW_NAME, job=NEW_JOB, release=NEW_RELEASE,
        source_run=SOURCE_RUN, resume_iteration=RESUME_ITERATION,
        target_iteration=TARGET_ITERATION, planned_updates=UPDATES,
        num_envs=NUM_ENVS, seed=SEED, task=TASK,
        checkpoint_path=SOURCE_RUN + f"/model_{RESUME_ITERATION}.pt",
        tensorboard={"url":"http://127.0.0.1:16006/#scalars","run_name":NEW_NAME,
                     "alias":record["tensorboard_alias"]},
    )
    sftp=client.open_sftp()
    try:
        with sftp.open(NEW_JOB+"/source_manifest.json","w") as stream:
            stream.write(json.dumps(record["source_manifest"],indent=2))
        with sftp.open(NEW_JOB+"/deployment.json","w") as stream:
            stream.write(json.dumps(record,indent=2))
    finally:sftp.close()
    return record


def main():
    ART.mkdir(parents=True,exist_ok=True)
    payloads=local_sources()
    client=connect()
    try:
        record=stage(client,payloads)
        record["run_name"]=NEW_NAME
        record=launch_smokes_and_training(client,record)
    finally:
        client.close()
    (ART/"deployment.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    print(json.dumps(record,indent=2),flush=True)


if __name__=="__main__":main()
