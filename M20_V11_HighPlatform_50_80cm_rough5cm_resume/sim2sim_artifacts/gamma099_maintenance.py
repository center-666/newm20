"""Auditable, in-place discount-only maintenance of the identified training job."""
from pathlib import Path
import datetime
import getpass
import hashlib
import json
import shlex
import sys
import paramiko

PROJECT = Path(__file__).resolve().parents[1]
BASE = '/mnt/afs2/zxmulu/isaac'
NAME = 'onepolicy_stairfix_8192_20261116_110019'
JOB = f'{BASE}/onepolicy_jobs/{NAME}'
RELEASE = f'{BASE}/onepolicy_releases/{NAME}'
CFG = 'source/m20_v11/m20_v11/one_policy_ppo_cfg.py'
CONTAINER = '9a1841e700d6'
PYTHON = f'{BASE}/envs/m20_project_py311/bin/python'
LOCAL_RECORD = PROJECT/'sim2sim_artifacts/gamma099_restart.json'


def command(text):
    _, out, err = client.exec_command(text, timeout=120)
    stdout, stderr = out.read().decode(), err.read().decode()
    code = out.channel.recv_exit_status()
    if stderr:
        print(stderr, flush=True)
    if code:
        raise RuntimeError(f'Command failed ({code}): {text}\n{stdout}')
    return stdout


def remote_python(source):
    return command('python3 - <<\'PY\'\n'+source+'\nPY')


client = paramiko.SSHClient()
client.load_host_keys(str(Path.home()/'.ssh/known_hosts'))
client.connect('10.12.92.139', port=2222, username='root',
               key_filename='C:/Users/zhongxin/shixidoc/zhongxin',
               passphrase=getpass.getpass('SSH key passphrase: '),
               look_for_keys=False, allow_agent=False, timeout=15)
sftp = client.open_sftp()
try:
    mode = sys.argv[1]
    if mode == 'inspect':
        print(command(f'docker inspect --format "{{{{json .Config.Cmd}}}}" {CONTAINER}'))
        print(command(f'tail -n 8 {JOB}/training.log'))
        print(remote_python(f"""
from pathlib import Path
root=Path({JOB!r})/'training/logs/rsl_rl/m20_one_policy_v11_actor_critic_context'
run=next(root.iterdir())
files=sorted(run.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[1]))
print('LATEST_CHECKPOINT',files[-1])
print('TENSORBOARD', (Path({JOB!r})/'tensorboard_current.json').read_text())
"""))
        print(command(f"docker exec {CONTAINER} bash -c 'grep -n -E \"def load|gamma|current_learning_iteration|num_learning_iterations\" {BASE}/envs/m20_project_py311/lib/python3.11/site-packages/rsl_rl/runners/on_policy_runner.py'"))
    elif mode == 'sync':
        old = sftp.open(RELEASE+'/'+CFG, 'rb').read()
        new = (PROJECT/CFG).read_bytes()
        assert b'self.algorithm.gamma = 0.995' in old
        assert b'self.algorithm.gamma = 0.99\n' in new
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        patch_dir = JOB+'/gamma099_'+stamp
        sftp.mkdir(patch_dir)
        with sftp.open(patch_dir+'/one_policy_ppo_cfg.before.py', 'wb') as f:
            f.write(old)
        old_manifest = sftp.open(RELEASE+'/SHA256SUMS', 'rb').read()
        with sftp.open(patch_dir+'/SHA256SUMS.before', 'wb') as f:
            f.write(old_manifest)
        # Preserve every other remote file/hash. Only this configuration changes.
        rows = old_manifest.decode().splitlines()
        digest = hashlib.sha256(new).hexdigest()
        found = 0
        for i, row in enumerate(rows):
            _, path = row.split(maxsplit=1)
            if path == CFG:
                rows[i] = digest+'  '+path
                found += 1
        assert found == 1
        with sftp.open(RELEASE+'/'+CFG, 'wb') as f:
            f.write(new)
        with sftp.open(RELEASE+'/SHA256SUMS', 'wb') as f:
            f.write(('\n'.join(rows)+'\n').encode())
        record = dict(job=JOB, release=RELEASE, patch_dir=patch_dir,
                      gamma_before=.995, gamma_after=.99, source_sha256=digest,
                      task='M20-OnePolicy-V11-History-v0',num_envs=8192,total_iteration_target=30000,
                      restart_mode='fresh',resume=False,seed=42)
        LOCAL_RECORD.write_text(json.dumps(record,indent=2),encoding='utf-8')
        print(command(f'python3 {RELEASE}/scripts/tools/check_source_bundle.py --hashes'))
        print(json.dumps(record,indent=2),flush=True)
    elif mode == 'stop':
        record=json.loads(LOCAL_RECORD.read_text())
        print(remote_python(f"""
from pathlib import Path
import json,subprocess,time
job=Path({JOB!r}); patch=Path({record['patch_dir']!r})
container={CONTAINER!r}
details=json.loads(subprocess.check_output(['docker','inspect',container]))[0]
assert details['State']['Running']
assert {RELEASE!r} in ' '.join(details['Config']['Cmd'])
procs=subprocess.check_output(['docker','exec',container,'ps','-eo','pid,args'],text=True)
matches=[line for line in procs.splitlines() if {RELEASE+'/scripts/reinforcement_learning/rsl_rl/train.py'!r} in line]
assert len(matches)==1,matches
pid=matches[0].strip().split()[0]
run=next((job/'training/logs/rsl_rl/m20_one_policy_v11_actor_critic_context').iterdir())
files=sorted(run.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[1]))
checkpoint=files[-1]
checkcode="import torch; p=torch.load("+repr(str(checkpoint))+",map_location='cpu',weights_only=False); assert 'actor_state_dict' in p and 'critic_state_dict' in p and 'optimizer_state_dict' in p; print('CHECKPOINT_OK',p['iter'],list(p.get('infos',{{}})))"
print(subprocess.check_output(['docker','exec',container,{PYTHON!r},'-c',checkcode],text=True),flush=True)
record={record!r}
record.update(restart_mode='fresh',resume=False,preserved_checkpoint=str(checkpoint),preserved_checkpoint_iteration=int(checkpoint.stem.split('_')[1]),old_container=container,old_training_pid=int(pid),stop_requested_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
(patch/'restart.json').write_text(json.dumps(record,indent=2))
subprocess.run(['docker','exec',container,'kill','-INT',pid],check=True)
print('STOP_REQUESTED',pid,flush=True)
"""))
    elif mode == 'launch':
        record=json.loads(LOCAL_RECORD.read_text())
        patch=record['patch_dir']
        wrapper=f'''"""Fresh gamma=.99 training; no checkpoint loading."""
import os,sys,runpy,json,datetime
from pathlib import Path
project=Path({RELEASE!r})
patch=Path({patch!r})
source=str(project/'source/m20_v11')
sys.path.insert(0,source)
os.environ['PYTHONPATH']=source+os.pathsep+os.environ.get('PYTHONPATH','')
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['PYTHONUNBUFFERED']='1'
temporary=patch/'runtime_tmp'
temporary.mkdir(exist_ok=True)
for name in ('TMPDIR','TEMP','TMP'):
    os.environ[name]=str(temporary)
os.chdir({JOB+'/training'!r})
script=project/'scripts/reinforcement_learning/rsl_rl/train.py'
sys.path.insert(0,str(script.parent))
sys.argv=[str(script),'--task','M20-OnePolicy-V11-History-v0','--headless','--device','cuda:0','--seed','42','--num_envs','8192','--max_iterations','30000','--run_name','onepolicy_gamma099_fresh']
print('GAMMA099_FRESH_LAUNCH',json.dumps(dict(argv=sys.argv,source=source,resume=False)),flush=True)
try:
    runpy.run_path(str(script),run_name='__main__')
except BaseException as error:
    (patch/'exit.json').write_text(json.dumps(dict(state='EXITED_WITH_EXCEPTION',error=repr(error))))
    raise
else:
    (patch/'exit.json').write_text(json.dumps(dict(state='COMPLETED')))
'''
        with sftp.open(patch+'/train_fresh.py','wb') as f:
            f.write(wrapper.encode())
        print(remote_python(f"""
import json,subprocess,time
from pathlib import Path
patch=Path({patch!r})
record=json.loads((patch/'restart.json').read_text())
state=json.loads(subprocess.check_output(['docker','inspect',{CONTAINER!r}]))[0]['State']
assert not state['Running'],state
assert not (patch/'launcher.pid').exists(),'Already launched'
command=['bash',{BASE+'/run_m20_docker_v3.sh'!r},'python',str(patch/'train_fresh.py')]
with (patch/'training.log').open('xb') as log:
    child=subprocess.Popen(command,cwd={JOB+'/training'!r},stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(patch/'launcher.pid').write_text(str(child.pid))
record.update(state='FRESH_TRAINING_LAUNCHED',resume=False,restart_mode='fresh',seed=42,launcher_pid=child.pid,launch_command=command,log=str(patch/'training.log'),launched_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
(patch/'restart.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2))
"""))
    elif mode == 'verify':
        record=json.loads(LOCAL_RECORD.read_text())
        # Publish the matching current-setting note without replacing other files.
        old_readme=sftp.open(RELEASE+'/README.md','rb').read()
        backup=record['patch_dir']+'/README.before.md'
        try:
            sftp.stat(backup)
        except FileNotFoundError:
            with sftp.open(backup,'wb') as f:
                f.write(old_readme)
        new_readme=(PROJECT/'README.md').read_bytes()
        with sftp.open(RELEASE+'/README.md','wb') as f:
            f.write(new_readme)
        rows=sftp.open(RELEASE+'/SHA256SUMS','rb').read().decode().splitlines()
        found=0
        for i,row in enumerate(rows):
            if row.split(maxsplit=1)[1]=='README.md':
                rows[i]=hashlib.sha256(new_readme).hexdigest()+'  README.md'
                found+=1
        assert found==1
        with sftp.open(RELEASE+'/SHA256SUMS','wb') as f:
            f.write(('\n'.join(rows)+'\n').encode())
        print(remote_python(f"""
from pathlib import Path
import json,hashlib,subprocess,os
job=Path({JOB!r});patch=Path({record['patch_dir']!r})
record=json.loads((patch/'restart.json').read_text())
runs=list((job/'training/logs/rsl_rl/m20_one_policy_v11_actor_critic_context').glob('*_onepolicy_gamma099_fresh'))
assert len(runs)==1,runs
run=runs[0]
text=(run/'params/agent.yaml').read_text()
for expected in ('gamma: 0.99\\n','resume: false','max_iterations: 30000'):
    assert expected in text,expected
assert 'num_envs: 8192' in (run/'params/env.yaml').read_text()
log=(patch/'training.log').read_text(errors='replace')
assert 'Loading model checkpoint from:' not in log
assert 'Learning iteration 0/30000' in log
assert (run/'model_0.pt').stat().st_size>0
assert hashlib.sha256(Path({RELEASE+'/'+CFG!r}).read_bytes()).hexdigest()==record['source_sha256']
view=job/'tensorboard_view'
old=view/'OnePolicy_gamma0995_previous'
if not old.exists():
    old.symlink_to((view/'OnePolicy_current').resolve())
pending=view/'OnePolicy_current.next'
assert not pending.exists()
pending.symlink_to(run)
os.replace(pending,view/'OnePolicy_current')
config=json.loads((job/'tensorboard_current.json').read_text())
config['runs']['OnePolicy_gamma0995_previous']=str(old.resolve())
config['runs']['OnePolicy_current']=str(run)
(job/'tensorboard_current.json').write_text(json.dumps(config,indent=2))
containers=subprocess.check_output(['docker','ps','--format','{{{{.ID}}}} {{{{.Names}}}}'],text=True)
record.update(state='FRESH_TRAINING_VERIFIED',run=str(run),checkpoint_zero=str(run/'model_0.pt'),runtime_gamma=.99,verified_resume=False,active_containers=containers)
(patch/'restart.json').write_text(json.dumps(record,indent=2))
prior=patch/'prior_worker_status.json'
if not prior.exists():
    prior.write_bytes((job/'status.json').read_bytes())
(job/'status.json').write_text(json.dumps(record,indent=2))
log_alias=job/'training_current.log'
if not log_alias.exists():
    log_alias.symlink_to(patch/'training.log')
print(json.dumps(record,indent=2))
print('RECENT_ITERATIONS')
import re
print(re.findall(r'Learning iteration [^\\n]+',log)[-5:])
"""))
        with sftp.open(record['patch_dir']+'/restart.json','rb') as f:
            LOCAL_RECORD.write_bytes(f.read())
        deployment=PROJECT/'sim2sim_artifacts/latest_deployment.json'
        meta=json.loads(deployment.read_text(encoding='utf-8'))
        active=json.loads(LOCAL_RECORD.read_text(encoding='utf-8'))
        meta['active_training']={key:active[key] for key in ('run','log','restart_mode','gamma_after','seed','num_envs')}
        deployment.write_text(json.dumps(meta,indent=2),encoding='utf-8')
        print(command(f'python3 {RELEASE}/scripts/tools/check_source_bundle.py --hashes'))
    elif mode == 'status':
        record=json.loads(LOCAL_RECORD.read_text())
        print(command('docker ps --format "{{.ID}} {{.Names}}"'))
        print(command(f'cat {record["patch_dir"]}/restart.json'))
        print(command(f'test ! -f {record["patch_dir"]}/training.log || tail -n 12 {record["patch_dir"]}/training.log'))
    else:
        raise ValueError(mode)
finally:
    sftp.close()
    client.close()
