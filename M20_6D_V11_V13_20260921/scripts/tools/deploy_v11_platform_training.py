"""Verified in-place source synchronization and fresh 8192-env training launch."""
from pathlib import Path
import datetime
import getpass
import hashlib
import json
import paramiko

ROOT=Path(__file__).resolve().parents[2]
BASE='/mnt/afs2/zxmulu/isaac'
RELEASE=BASE+'/onepolicy_releases/m20_v11_6d_20260921'
JOB=BASE+'/onepolicy_jobs/v11_platform_8192_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
PREVIOUS=json.loads((ROOT/'latest_platform_training.json').read_text(encoding='utf-8'))
if PREVIOUS.get('task')!='M20-HighPlatform-V11-Foundation-v0' or not PREVIOUS.get('resume',False):
    raise RuntimeError('Refusing to replace an unrecognized/non-resumed prior platform run')
if not str(PREVIOUS.get('job','')).startswith(BASE+'/onepolicy_jobs/'):
    raise RuntimeError('Prior training job path is outside the allowed workspace')
if not str(PREVIOUS.get('patch','')).startswith(PREVIOUS['job']+'/'):
    raise RuntimeError('Prior launcher path is outside its recorded training job')
client=paramiko.SSHClient();client.load_host_keys(str(Path.home()/'.ssh/known_hosts'))
client.connect('10.12.92.139',port=2222,username='root',key_filename='C:/Users/zhongxin/shixidoc/zhongxin',
    passphrase=getpass.getpass('SSH key passphrase: '),look_for_keys=False,allow_agent=False,timeout=15)
sftp=client.open_sftp()
def run(code):
    _,out,err=client.exec_command("python3 - <<'PY'\n"+code+"\nPY",timeout=120)
    result=out.read().decode();error=err.read().decode()
    if out.channel.recv_exit_status():raise RuntimeError(result+error)
    print(result,error,flush=True)
    return result
try:
    # Stop only the previously recorded resume job, after confirming its final
    # checkpoint is present. Existing runs and checkpoints remain on disk.
    run(f"""
import json,subprocess
previous=json.loads({json.dumps(PREVIOUS)!r})
checkpoint=previous.get('checkpoint')
assert checkpoint and checkpoint.startswith({BASE+'/onepolicy_jobs/'!r})
assert subprocess.run(['test','-f',checkpoint]).returncode==0,checkpoint
container=previous.get('container','').lstrip('/')
if container:
 matches=[]
 for cid in subprocess.check_output(['docker','ps','-aq'],text=True).split():
  d=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
  if d.get('Name','').lstrip('/')==container:matches.append((cid,d))
 assert len(matches)<=1,matches
 if matches:
  cid,d=matches[0]
  expected=previous['patch']+'/launch.py'
  command=' '.join(d['Config'].get('Cmd',[]))
  assert expected in command,(expected,command)
  if d['State']['Running']:
   subprocess.run(['docker','stop','--time','20',cid],check=True)
   print('PREVIOUS_RESUME_STOPPED',container,cid)
  else:print('PREVIOUS_RESUME_ALREADY_STOPPED',container,cid)
 else:print('PREVIOUS_RESUME_CONTAINER_ABSENT',container)
else:print('NO_PREVIOUS_CONTAINER_RECORDED')
print('PREVIOUS_CHECKPOINT_PRESERVED',checkpoint)
""")
    sftp.mkdir(JOB);sftp.mkdir(JOB+'/source_snapshot')
    # Synchronize only portable Python source. Record exact files before changing.
    package=ROOT/'source/rl_training/rl_training'
    files=list(package.glob('v11_high_platform*.py'))+list(package.glob('v11_platform*.py'))+[package/'v11_edge_geometry.py',package/'v11_stair_episode_metrics.py',package/'v11_stair_entry.py',package/'v11_terrain_tracker.py']
    mdp=package/'tasks/manager_based/locomotion/velocity/mdp'
    files += [mdp/'perceptive_spatial.py',mdp/'v11_continuous.py']
    cfg=package/'tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20'
    files += [cfg/'v11_platform_foundation_env_cfg.py',cfg/'v11_continuous_env_cfg.py']
    manifest=[]
    for path in files:
        name=path.relative_to(ROOT).as_posix();data=path.read_bytes();target=RELEASE+'/'+name
        with sftp.open(target,'rb') as f:old=f.read()
        if old!=data:
            with sftp.open(JOB+'/source_snapshot/'+name.replace('/','__')+'.before','wb') as f:f.write(old)
            with sftp.open(target,'wb') as f:f.write(data)
        digest=hashlib.sha256(data).hexdigest()
        with sftp.open(JOB+'/source_snapshot/'+name.replace('/','__'),'wb') as f:f.write(data)
        manifest.append(dict(path=name,sha256=digest,changed=old!=data))
    with sftp.open(JOB+'/source_manifest.json','w') as f:f.write(json.dumps(manifest,indent=2))
    wrapper=f'''import os,sys,runpy,json,traceback,time
from pathlib import Path
job=Path({JOB!r});project=Path({RELEASE!r})
os.chdir(job)
source=str(project/'source/rl_training');sys.path.insert(0,source)
os.environ['PYTHONPATH']=source+os.pathsep+os.environ.get('PYTHONPATH','')
os.environ['PYTHONUNBUFFERED']='1'
script=project/'scripts/reinforcement_learning/rsl_rl/train.py'
sys.path.insert(0,str(script.parent))
sys.argv=[str(script),'--task','M20-HighPlatform-V11-Foundation-v0','--headless','--device','cuda:0','--seed','42','--num_envs','8192','--max_iterations','30000','--run_name','v11_platform_fresh']
print('FRESH_START',json.dumps(sys.argv),flush=True)
try:runpy.run_path(str(script),run_name='__main__')
except BaseException as error:
 traceback.print_exc()
 (job/'exit.json').write_text(json.dumps(dict(state='FAILED',error=repr(error))))
 raise
else:(job/'exit.json').write_text(json.dumps(dict(state='COMPLETED')))
'''
    with sftp.open(JOB+'/launch.py','w') as f:f.write(wrapper)
    record=json.loads(run(f"""
from pathlib import Path
import subprocess,json,time
job=Path({JOB!r})
with (job/'training.log').open('xb') as out:
 p=subprocess.Popen(['bash',{BASE+'/run_m20_docker_v3.sh'!r},'python',str(job/'launch.py')],stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
d=dict(job=str(job),release={RELEASE!r},task='M20-HighPlatform-V11-Foundation-v0',num_envs=8192,iterations=30000,seed=42,resume=False,actor_dim=63,critic_dim=568,pid=p.pid,state='STARTING',started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
(job/'status.json').write_text(json.dumps(d,indent=2))
print(json.dumps(d))
"""))
    (ROOT/'latest_platform_training.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
finally:sftp.close();client.close()
