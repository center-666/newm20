"""Deploy reviewed local changes, smoke, resume exact prior 8000, then scoped retention."""
from pathlib import Path
import argparse,datetime,getpass,hashlib,json,paramiko,shlex

ROOT=Path(__file__).resolve().parents[2]
RECORD=ROOT/'resume8000_reviewed.json'
BASE='/mnt/afs2/zxmulu/isaac'

def remote(c,code):
    _,out,err=c.exec_command("python3 - <<'PY'\n"+code+"\nPY",timeout=120)
    result=out.read().decode(errors='replace');error=err.read().decode(errors='replace')
    if out.channel.recv_exit_status():raise RuntimeError(result+error)
    print(result,error,flush=True)
    return result

def write(s,path,data):
    with s.open(path,'wb') as f:f.write(data.encode() if isinstance(data,str) else data)

def stage(c):
    if RECORD.exists():raise RuntimeError('Existing deployment record; use status')
    prev=json.loads((ROOT/'latest_platform_training.json').read_text())
    assert prev['run_name']=='v11_platform_fresh_reapply_20261118_222356'
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    job=BASE+'/onepolicy_jobs/stair_platform_resume8000_'+stamp
    d=dict(job=job,release=prev['release'],previous=prev,checkpoint=prev['run_dir']+'/model_8000.pt',
           run_name='stair_platform_resume8000_'+stamp,task=prev['task'],num_envs=8192,
           resume=True,resume_iteration=8000,target_iteration=30000,remaining_iterations=22000,
           state='STAGING',started_local=datetime.datetime.now().astimezone().isoformat())
    remote(c,f'''
from pathlib import Path
import json,subprocess,hashlib
base=Path('/mnt/afs2/zxmulu').resolve();run=Path({prev['run_dir']!r}).resolve();cp=Path({d['checkpoint']!r})
assert base in run.parents and cp.is_file() and not cp.is_symlink()
assert cp.stat().st_size>1000000
container=json.loads(subprocess.check_output(['docker','inspect',{prev['container']!r}]))[0]
assert {prev['job']+'/launch.py'!r} in ' '.join(container['Config'].get('Cmd',[]))
if container['State']['Running']:subprocess.run(['docker','stop','--time','30',{prev['container']!r}],check=True)
job=Path({job!r});job.mkdir();(job/'source_before').mkdir();(job/'source_snapshot').mkdir()
(job/'previous_training.json').write_text({json.dumps(prev,indent=2)!r})
print('PRESERVED_8000_SHA256',hashlib.sha256(cp.read_bytes()).hexdigest())
''')
    RECORD.write_text(json.dumps(d,indent=2))
    files=['source/rl_training/rl_training/'+name for name in (
        'v11_high_platform.py','v11_high_platform_core.py','v11_high_platform_cfg.py',
        'v11_platform_transition.py','v11_platform_training_env.py','v11_stair_episode_metrics.py',
        'v11_edge_geometry.py','v11_stair_entry.py','v11_terrain_tracker.py',
        'tasks/manager_based/locomotion/velocity/mdp/v11_continuous.py',
        'tasks/manager_based/locomotion/velocity/mdp/perceptive_spatial.py',
        'tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/v11_continuous_env_cfg.py',
        'tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/v11_platform_foundation_env_cfg.py')]
    files+=['scripts/tools/'+n for n in ('smoke_v11_platform_foundation.py','test_v11_terrain_tracker.py',
        'test_v11_stair_entry.py','test_v11_single_high_platform.py','test_v11_platform_style.py',
        'test_v11_stair_target_integration.py','test_v11_platform_transition.py','test_terrain_episode_metrics.py')]
    s=c.open_sftp();manifest=[]
    try:
        for rel in files:
            data=(ROOT/rel).read_bytes();compile(data,rel,'exec');target=d['release']+'/'+rel
            try:
                with s.open(target,'rb') as f:before=f.read()
            except FileNotFoundError:before=None
            name=rel.replace('/','__')
            if before is not None:write(s,job+'/source_before/'+name,before)
            write(s,job+'/source_snapshot/'+name,data)
            write(s,target+'.resume8000_upload',data);s.posix_rename(target+'.resume8000_upload',target)
            with s.open(target,'rb') as f:assert f.read()==data
            manifest.append(dict(path=rel,sha256=hashlib.sha256(data).hexdigest(),before_sha256=hashlib.sha256(before).hexdigest() if before else None))
        d['manifest']=manifest;d['state']='STAGED'
        write(s,job+'/source_manifest.json',json.dumps(d,indent=2))
        wrapper=f'''import os,sys,runpy
from pathlib import Path
release=Path({d['release']!r});job=Path({job!r});os.chdir(job)
sys.path.insert(0,str(release/'source/rl_training'))
script=release/'scripts/tools/smoke_v11_platform_foundation.py'
sys.argv=[str(script),'--headless','--device','cuda:0','--output',str(job/'smoke.json')]
runpy.run_path(str(script),run_name='__main__')
'''
        write(s,job+'/validate.py',wrapper)
    finally:s.close()
    RECORD.write_text(json.dumps(d,indent=2))
    remote(c,f'''
import subprocess
from pathlib import Path
job=Path({job!r})
with (job/'smoke.log').open('xb') as log:
 p=subprocess.Popen(['bash',{BASE+'/run_m20_docker_v3.sh'!r},'python',str(job/'validate.py')],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print('SMOKE_STARTED',p.pid)
''')

def status(c):
    d=json.loads(RECORD.read_text())
    remote(c,f'''
from pathlib import Path
import subprocess,json,re
job=Path({d['job']!r})
for name in ('smoke.json','smoke.log','training.log'):
 p=job/name
 if p.exists():print(name,p.read_text(errors='replace')[-5000:])
print(subprocess.check_output(['docker','ps','--format','{{{{.Names}}}} {{{{.Status}}}}'],text=True))
''')

def launch(c):
    d=json.loads(RECORD.read_text());job=d['job'];release=d['release']
    remote(c,f'''
from pathlib import Path
import json,hashlib,subprocess
job=Path({job!r});r=json.loads((job/'smoke.json').read_text());assert r['status']=='PASS' and r['ppo_updates']==1 and r['checkpoint_reload']
assert not (job/'training.log').exists(),'Launch already requested'
for row in {d['manifest']!r}:assert hashlib.sha256((Path({release!r})/row['path']).read_bytes()).hexdigest()==row['sha256'],row['path']
assert Path({d['checkpoint']!r}).is_file()
print('SMOKE_AND_MANIFEST_VERIFIED')
''')
    wrapper=f'''import os,sys,runpy,json,hashlib
from pathlib import Path
job=Path({job!r});release=Path({release!r});os.chdir(job)
sys.path.insert(0,str(release/'source/rl_training'))
os.environ['PYTHONPATH']=str(release/'source/rl_training')+os.pathsep+os.environ.get('PYTHONPATH','')
os.environ['PYTHONUNBUFFERED']='1'
# Only the source checkpoint is linked; new optimizer/iteration loads are true resume.
root=job/'logs/rsl_rl/M20-V11-Platform-Foundation/resume_source';root.mkdir(parents=True,exist_ok=True)
cp=root/'model_8000.pt'
if not cp.exists():cp.symlink_to({d['checkpoint']!r})
script=release/'scripts/reinforcement_learning/rsl_rl/train.py';sys.path.insert(0,str(script.parent))
sys.argv=[str(script),'--task',{d['task']!r},'--headless','--device','cuda:0','--seed','42','--num_envs','8192',
 '--max_iterations','22000','--resume','--load_run','resume_source','--checkpoint','model_8000.pt','--run_name',{d['run_name']!r}]
print('RESUME8000_SOURCE',str(cp.resolve()),hashlib.sha256(cp.read_bytes()).hexdigest(),flush=True)
print('RELEASE_SOURCE',str(release),flush=True)
runpy.run_path(str(script),run_name='__main__')
'''
    s=c.open_sftp();write(s,job+'/launch.py',wrapper);s.close()
    remote(c,f'''
from pathlib import Path
import subprocess
job=Path({job!r})
with (job/'training.log').open('xb') as log:
 p=subprocess.Popen(['bash',{BASE+'/run_m20_docker_v3.sh'!r},'python',str(job/'launch.py')],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print('TRAINING_STARTED',p.pid)
''')
    d['state']='STARTING';RECORD.write_text(json.dumps(d,indent=2))

def finalize(c):
    d=json.loads(RECORD.read_text())
    result=remote(c,f'''
from pathlib import Path
import json,re,subprocess,hashlib
job=Path({d['job']!r});old=Path({d['previous']['run_dir']!r})
assert str(old.resolve())=={d['previous']['run_dir']!r} and not old.is_symlink()
assert Path('/mnt/afs2/zxmulu').resolve() in old.resolve().parents
log=(job/'training.log').read_text(errors='replace');it=[int(x) for x in re.findall(r'Learning iteration\\s+(\\d+)/',log)]
assert it and max(it)>8000 and 'model_8000.pt' in log
assert 'Traceback (most recent call last)' not in log
runs=list((job/'logs/rsl_rl/M20-V11-Platform-Foundation').glob('*'+{d['run_name']!r}));assert len(runs)==1
run=runs[0];agent=(run/'params/agent.yaml').read_text();env=(run/'params/env.yaml').read_text()
assert 'resume: true' in agent and 'terrain_identity_tracking: true' in env and 'double_high_platform' in env
assert 'high_platform_wall_impact:' in env and 'transition_first_tread_bypass:' in env
containers=[]
for cid in subprocess.check_output(['docker','ps','-q'],text=True).split():
 info=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
 if {d['job']+'/launch.py'!r} in ' '.join(info['Config'].get('Cmd',[])):containers.append(info['Name'].lstrip('/'))
assert len(containers)==1
view=Path('/mnt/afs2/zxmulu/isaac/onepolicy_jobs/v11_platform_global4_20261116_203411/tensorboard_view');link=view/{d['run_name']!r}
if not link.exists():link.symlink_to(run,target_is_directory=True)
cp=old/'model_8000.pt';assert cp.is_file() and not cp.is_symlink();checksum=hashlib.sha256(cp.read_bytes()).hexdigest()
old_container=json.loads(subprocess.check_output(['docker','inspect',{d['previous']['container']!r}]))[0]
assert not old_container['State']['Running']
delete=[];keep=[]
for f in old.iterdir():
 match=re.fullmatch(r'model_(\\d+)\\.pt',f.name)
 if not match:continue
 assert f.is_file() and not f.is_symlink() and f.resolve().parent==old.resolve()
 row=dict(name=f.name,bytes=f.stat().st_size)
 (delete if int(match[1])%2000 else keep).append(row)
audit=dict(directory=str(old),delete=delete,keep=keep,source8000_sha256=checksum)
(job/'retention_plan.json').write_text(json.dumps(audit,indent=2))
for row in delete:(old/row['name']).unlink()
assert hashlib.sha256(cp.read_bytes()).hexdigest()==checksum
(job/'retention_completed.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(dict(run_dir=str(run),container=containers[0],latest_verified_iteration=max(it),deleted_count=len(delete),kept=keep,tensorboard_alias=str(link),source8000_sha256=checksum)))
''')
    data=json.loads(result.strip().splitlines()[-1]);d.update(data);d['state']='RUNNING'
    d['tensorboard']=dict(url='http://127.0.0.1:16006/#scalars',run_name=d['run_name'],logdir_alias=d['tensorboard_alias'])
    RECORD.write_text(json.dumps(d,indent=2));(ROOT/'latest_platform_training.json').write_text(json.dumps(d,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['stage','status','launch','finalize']);args=parser.parse_args()
    c=paramiko.SSHClient();c.load_host_keys(str(Path.home()/'.ssh/known_hosts'))
    c.connect('10.12.92.139',port=2222,username='root',key_filename=str(ROOT.parents[1]/'zhongxin'),
              passphrase=getpass.getpass('SSH key passphrase: '),look_for_keys=False,allow_agent=False,timeout=20)
    try:globals()[args.action](c)
    finally:c.close()
