"""Explicit repaired-stair deployment from the user-selected old job.

Stages are resumable; obsolete job removal requires a saved new checkpoint.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import sys
import shlex
import getpass
import paramiko

ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/'artifacts/stair_resume_repaired_20261120'
RECORD=ART/'deployment_record.json'
BASE='/mnt/afs2/zxmulu/isaac'
RELEASE=BASE+'/onepolicy_releases/m20_v11_6d_20260921'
OLD=BASE+'/onepolicy_jobs/stair_platform_resume8000_20261119_153921'
BAD=BASE+'/onepolicy_jobs/stair_platform_resume_latest_20261119_211039'
VIEW=BASE+'/onepolicy_jobs/v11_platform_global4_20261116_203411/tensorboard_view'
FILES=[
 'source/rl_training/rl_training/'+name for name in (
 'v11_high_platform.py','v11_high_platform_core.py','v11_high_platform_cfg.py','v11_first_swing.py',
 'v11_b1_course.py','v11_b1_course_cfg.py',
 'v11_platform_transition.py','v11_platform_training_env.py','v11_stair_episode_metrics.py',
 'tasks/manager_based/locomotion/velocity/mdp/v11_continuous.py',
 'tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/v11_continuous_env_cfg.py',
 'tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/v11_platform_foundation_env_cfg.py')
]+['scripts/tools/smoke_v11_platform_foundation.py']


def remote(c,code):
    _,out,err=c.exec_command('python3 -c '+shlex.quote(code),timeout=90)
    raw=out.read().decode();error=err.read().decode()
    if out.channel.recv_exit_status():raise RuntimeError(raw+'\n'+error)
    return json.loads(raw)


def save(d):
    RECORD.write_text(json.dumps(d,indent=2),encoding='utf8')


def upload(c,path,data):
    if isinstance(data,str):data=data.encode()
    s=c.open_sftp()
    try:
        with s.open(path,'wb') as f:f.write(data)
    finally:s.close()


def stage(c, run_prefix='stair_support_repaired_resume11400_', target_iteration=30000):
    assert not RECORD.exists(),'Use existing deployment record'
    source=json.loads((ART/'source_inspection.json').read_text())
    name=run_prefix+datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    job=BASE+'/onepolicy_jobs/'+name
    d=dict(run_name=name,job=job,release=RELEASE,task='M20-HighPlatform-V11-Foundation-v0',
        source=source,source_checkpoint=source['checkpoint'],resume_iteration=source['iteration'],
        target_iteration=target_iteration,remaining_iterations=target_iteration-source['iteration'],num_envs=8192,seed=42,
        resume=True,actor_dim=63,critic_dim=568,state='STAGING')
    result=remote(c,f'''
from pathlib import Path
import hashlib,json,subprocess
job=Path({job!r});cp=Path({source['checkpoint']!r});source_job=Path({source['source_job']!r}).resolve()
jobs=Path({(BASE+'/onepolicy_jobs')!r}).resolve()
assert source_job.parent==jobs and source_job in cp.resolve().parents and cp.is_file()
assert hashlib.sha256(cp.read_bytes()).hexdigest()=={source['sha256']!r}
assert {target_iteration}>int({source['iteration']})
assert not job.exists();job.mkdir()
for name in ('source_before','source_snapshot'):(job/name).mkdir()
stopped=[]
for cid in subprocess.check_output(['docker','ps','-q'],text=True).split():
 info=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
 if {BAD+'/launch.py'!r} in ' '.join(info['Config'].get('Cmd',[])):
  subprocess.run(['docker','stop','--time','30',cid],check=True,stdout=subprocess.PIPE)
  stopped.append(info['Name'].lstrip('/'))
print(json.dumps(dict(stopped_obsolete_containers=stopped)))
''')
    d.update(result);save(d)
    manifest=[];s=c.open_sftp()
    try:
        for rel in FILES:
            payload=(ROOT/rel).read_bytes();compile(payload,rel,'exec')
            target=RELEASE+'/'+rel
            try:
                with s.open(target,'rb') as f:before=f.read()
            except FileNotFoundError:
                before=None
            name=rel.replace('/','__')
            for target_path,data in [(job+'/source_before/'+name,before),(job+'/source_snapshot/'+name,payload),(target+'.upload',payload)]:
                if data is None:continue
                with s.open(target_path,'wb') as f:f.write(data)
            s.posix_rename(target+'.upload',target)
            with s.open(target,'rb') as f:assert f.read()==payload
            manifest.append(dict(path=rel,sha256=hashlib.sha256(payload).hexdigest(),before_sha256=hashlib.sha256(before).hexdigest() if before is not None else None))
    finally:s.close()
    d['source_manifest']=manifest;save(d)
    upload(c,job+'/source_manifest.json',json.dumps(manifest,indent=2))
    wrapper=f'''import os,sys,runpy
from pathlib import Path
job=Path({job!r});release=Path({RELEASE!r});os.chdir(job)
source=str(release/'source/rl_training');sys.path.insert(0,source)
os.environ['PYTHONPATH']=source+os.pathsep+os.environ.get('PYTHONPATH','')
os.environ['PYTHONUNBUFFERED']='1'
script=release/'scripts/tools/smoke_v11_platform_foundation.py'
sys.argv=[str(script),'--headless','--device','cuda:0','--output',str(job/'smoke.json')]
runpy.run_path(str(script),run_name='__main__')
'''
    upload(c,job+'/validate.py',wrapper)
    result=remote(c,f'''
from pathlib import Path
import subprocess,json
job=Path({job!r})
with (job/'smoke.log').open('xb') as log:
 p=subprocess.Popen(['bash',{BASE+'/run_m20_docker_v3.sh'!r},'python',str(job/'validate.py')],cwd=job,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print(json.dumps(dict(smoke_pid=p.pid)))
''')
    d.update(result);d['state']='VALIDATING';save(d);print(json.dumps(d,indent=2))


def status(c,d):
    r=remote(c,f'''
from pathlib import Path
import json,subprocess
job=Path({d['job']!r});smoke=job/'smoke.json'
r=dict(smoke=json.loads(smoke.read_text()) if smoke.exists() else None,
 smoke_tail=(job/'smoke.log').read_text(errors='replace')[-4500:])
r['training_tail']=(job/'training.log').read_text(errors='replace')[-4000:] if (job/'training.log').exists() else ''
r['docker_ps']=subprocess.check_output(['docker','ps','--format','{{{{.Names}}}} {{{{.Status}}}}'],text=True)
print(json.dumps(r))
''')
    (ART/'last_status.json').write_text(json.dumps(r,indent=2),encoding='utf8');print(json.dumps(r,indent=2))


def launch(c,d):
    assert d['state']=='VALIDATING'
    r=remote(c,f'''from pathlib import Path
import json
p=Path({d['job']!r})/'smoke.json';r=json.loads(p.read_text())
assert r['status']=='PASS' and r['ppo_updates']==1 and r['checkpoint_reload']
print(json.dumps(r))''')
    d['smoke_report']=r;source=d['source'];job=d['job']
    wrapper=f'''import os,sys,runpy,hashlib,json
from pathlib import Path
job=Path({job!r});release=Path({RELEASE!r});os.chdir(job)
source=str(release/'source/rl_training');sys.path.insert(0,source)
os.environ['PYTHONPATH']=source+os.pathsep+os.environ.get('PYTHONPATH','')
os.environ['PYTHONUNBUFFERED']='1'
resume=job/'logs/rsl_rl/M20-V11-Platform-Foundation/resume_source';resume.mkdir(parents=True,exist_ok=True)
checkpoint=resume/'model_{d['resume_iteration']}.pt'
if not checkpoint.exists():checkpoint.symlink_to({d['source_checkpoint']!r})
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()=={source['sha256']!r}
script=release/'scripts/reinforcement_learning/rsl_rl/train.py';sys.path.insert(0,str(script.parent))
sys.argv=[str(script),'--task',{d['task']!r},'--headless','--device','cuda:0','--seed','42','--num_envs','8192',
 '--max_iterations',{str(d['remaining_iterations'])!r},'--resume','--load_run','resume_source','--checkpoint',checkpoint.name,'--run_name',{d['run_name']!r}]
print('RESUME_SOURCE',json.dumps(dict(checkpoint=str(checkpoint.resolve()),sha256={source['sha256']!r},args=sys.argv)),flush=True)
runpy.run_path(str(script),run_name='__main__')
'''
    upload(c,job+'/launch.py',wrapper)
    r=remote(c,f'''
from pathlib import Path
import json,subprocess
job=Path({job!r})
with (job/'training.log').open('xb') as log:
 p=subprocess.Popen(['bash',{BASE+'/run_m20_docker_v3.sh'!r},'python',str(job/'launch.py')],cwd=job,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print(json.dumps(dict(launcher_pid=p.pid)))
''')
    d.update(r);d['state']='STARTING';save(d);print(json.dumps(d,indent=2))


def finalize(c,d):
    assert d['state'] in ('STARTING','RUNNING')
    r=remote(c,f'''
from pathlib import Path
import json,hashlib,subprocess,shutil
job=Path({d['job']!r}).resolve();base=Path({BASE+'/onepolicy_jobs'!r}).resolve()
bad=Path({BAD!r});old=Path({OLD!r}).resolve()
assert job.parent==base and old.parent==base and bad.parent.resolve()==base
assert bad.name=='stair_platform_resume_latest_20261119_211039' and not bad.is_symlink()
assert bad.resolve()!=job and bad.resolve()!=old
runs=list((job/'logs/rsl_rl/M20-V11-Platform-Foundation').glob('*'+{d['run_name']!r}))
assert len(runs)==1,runs
run=runs[0];cp=max(run.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[-1]))
assert cp.stat().st_size>1000000
iteration=int(cp.stem.split('_')[-1]);assert iteration>={d['resume_iteration']}
env=(run/'params/env.yaml').read_text();agent=(run/'params/agent.yaml').read_text()
assert 'enable_stair_credit_repair: true' in env and 'transition_descent_four_support:' in env and 'high_platform_heading:' in env
assert 'resume: true' in agent
containers=[]
for cid in subprocess.check_output(['docker','ps','-q'],text=True).split():
 info=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
 cmd=' '.join(info['Config'].get('Cmd',[]))
 assert {BAD+'/launch.py'!r} not in cmd,'Obsolete training is still running'
 if {d['job']+'/launch.py'!r} in cmd:containers.append(info['Name'].lstrip('/'))
assert len(containers)==1
view=Path({VIEW!r});view.mkdir(parents=True,exist_ok=True)
alias=view/{d['run_name']!r}
if not alias.exists():alias.symlink_to(run,target_is_directory=True)
removed_aliases=[]
for p in view.iterdir():
 if p.is_symlink() and (p.resolve()==bad.resolve() or bad.resolve() in p.resolve().parents):
  removed_aliases.append(str(p));p.unlink()
assert Path({d['source_checkpoint']!r}).is_file()
assert hashlib.sha256(Path({d['source_checkpoint']!r}).read_bytes()).hexdigest()=={d['source']['sha256']!r}
deleted_models=[str(p.relative_to(bad)) for p in bad.rglob('model_*.pt')] if bad.exists() else []
if bad.exists():shutil.rmtree(bad)
assert not bad.exists()
print(json.dumps(dict(run_dir=str(run),container=containers[0],checkpoint=str(cp),latest_verified_iteration=iteration,
 tensorboard_alias=str(alias),deleted_training_directory=str(bad),deleted_model_count=len(deleted_models),
 deleted_models=deleted_models,removed_tensorboard_aliases=removed_aliases,source_checkpoint_preserved=True)))
''')
    d.update(r);d['state']='RUNNING';d['tensorboard']=dict(url='http://127.0.0.1:16006/#scalars',run_name=d['run_name'])
    save(d);(ROOT/'latest_platform_training.json').write_text(json.dumps(d,indent=2),encoding='utf8')
    upload(c,d['job']+'/deployment_record.json',json.dumps(d,indent=2));print(json.dumps(d,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['stage','status','launch','finalize']);args=p.parse_args()
    ART.mkdir(exist_ok=True)
    c=paramiko.SSHClient();c.load_system_host_keys()
    c.connect('10.12.92.139',port=2222,username='root',key_filename=str(ROOT.parent.parent/'zhongxin'),
        passphrase=getpass.getpass('SSH passphrase: '),look_for_keys=False,allow_agent=False,timeout=20)
    try:
        if args.action=='stage':stage(c)
        else:globals()[args.action](c,json.loads(RECORD.read_text()))
    finally:c.close()
