"""Restart the current platform job from initialization without deleting data."""
import datetime,json
import resume_platform_credit as deploy

JOB=deploy.JOB;RELEASE=deploy.RELEASE;BASE=deploy.BASE
OLD_PATCH=JOB+'/platform_fresh_20261117_190701'
STAMP=datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
PATCH=JOB+'/platform_fresh_'+STAMP
RUN_NAME='v11_platform_fresh_'+STAMP

def main():
 c=deploy.connect()
 try:
  deploy.remote_python(c,f'''
import json,subprocess
from pathlib import Path
job=Path({JOB!r}).resolve();patch=Path({OLD_PATCH!r}).resolve()
assert job in patch.parents and patch.is_dir()
matches=[]
for cid in subprocess.check_output(['docker','ps','-q'],text=True).split():
 d=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
 if str(patch/'launch.py') in ' '.join(d['Config'].get('Cmd',[])):matches.append((cid,d['Name']))
assert len(matches)<=1,matches
for cid,name in matches:
 subprocess.run(['docker','stop','--time','20',cid],check=True)
 print('STOPPED_PREVIOUS_RESUME',name,cid)
''',timeout=120)
  s=c.open_sftp();s.mkdir(PATCH)
  wrapper=f'''import os,sys,runpy,json\nfrom pathlib import Path\njob=Path({JOB!r});release=Path({RELEASE!r});os.chdir(job)\nsource=str(release/'source/rl_training');sys.path.insert(0,source)\nos.environ['PYTHONPATH']=source+os.pathsep+os.environ.get('PYTHONPATH','')\nos.environ['PYTHONUNBUFFERED']='1'\nscript=release/'scripts/reinforcement_learning/rsl_rl/train.py';sys.path.insert(0,str(script.parent))\nsys.argv=[str(script),'--task','M20-HighPlatform-V11-Foundation-v0','--headless','--device','cuda:0','--seed','42','--num_envs','8192','--max_iterations','30000','--run_name',{RUN_NAME!r}]\nprint('FRESH_ARGS='+json.dumps(sys.argv),flush=True)\nrunpy.run_path(str(script),run_name='__main__')\n'''
  with s.open(PATCH+'/launch.py','w') as f:f.write(wrapper)
  # Sync this fresh run's source atomically after the previous container stops.
  files=('source/rl_training/rl_training/v11_high_platform_core.py',
         'source/rl_training/rl_training/v11_stair_entry.py',
         'source/rl_training/rl_training/v11_terrain_tracker.py',
         'source/rl_training/rl_training/v11_high_platform.py',
         'source/rl_training/rl_training/v11_high_platform_cfg.py',
         'source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/v11_continuous_env_cfg.py',
         'source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/v11_platform_foundation_env_cfg.py',
         'source/rl_training/rl_training/v11_platform_transition.py',
         'source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/mdp/v11_continuous.py',
         'scripts/tools/smoke_v11_platform_foundation.py')
  for rel in files:
   data=(deploy.ROOT/rel).read_bytes()
   with s.open(RELEASE+'/'+rel,'wb') as f:f.write(data)
  s.close()
  out=deploy.remote_python(c,f'''
import json,subprocess,time
from pathlib import Path
patch=Path({PATCH!r});job=Path({JOB!r})
with (patch/'training.log').open('xb') as log:
 p=subprocess.Popen(['bash',{BASE+'/run_m20_docker_v3.sh'!r},'python',str(patch/'launch.py')],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
record=dict(job=str(job),patch=str(patch),run_name={RUN_NAME!r},pid=p.pid,resume=False,iterations=30000,num_envs=8192,save_interval=200,started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
(patch/'fresh.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
''')
  record=json.loads(out.strip().splitlines()[-1])
  (deploy.ROOT/'platform_fresh_training.json').write_text(json.dumps(record,indent=2),encoding='utf8')
  deploy.remote_python(c,f'''
import json,subprocess,time
from pathlib import Path
patch=Path({PATCH!r});root=Path({JOB!r})/'logs/rsl_rl/M20-V11-Platform-Foundation';name={RUN_NAME!r}
for attempt in range(100):
 for cid in subprocess.check_output(['docker','ps','-aq'],text=True).split():
  d=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
  if str(patch/'launch.py') in ' '.join(d['Config'].get('Cmd',[])):
   log=subprocess.run(['docker','logs',cid],capture_output=True,text=True);text=log.stdout+'\\n'+log.stderr
   if 'Traceback' in text:raise RuntimeError(text[-8000:])
   if 'Learning iteration' in text:
    assert 'Loading model checkpoint from:' not in text
    runs=list(root.glob('*'+name));assert len(runs)==1,runs
    run=runs[0];agent=(run/'params/agent.yaml').read_text();assert 'resume: false' in agent and 'save_interval: 200' in agent
    view=Path({JOB!r})/'tensorboard_view';link=view/('high_platform_fresh_'+name)
    if not link.exists():link.symlink_to(run,target_is_directory=True)
    print('FRESH_TRAINING_VERIFIED',json.dumps(dict(container=d['Name'],run=str(run),tensorboard=str(link))))
    raise SystemExit(0)
 time.sleep(5)
raise RuntimeError('fresh training iteration not observed')
''',timeout=580)
 finally:c.close()

if __name__=='__main__':main()
