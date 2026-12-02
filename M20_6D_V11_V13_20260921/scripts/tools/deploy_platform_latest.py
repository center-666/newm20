"""Validate and resume the latest platform run without deleting checkpoints."""
import datetime, hashlib, json, time
from pathlib import Path
import resume_platform_credit as deploy

ROOT=deploy.ROOT
JOB=deploy.JOB
RELEASE=deploy.RELEASE
PATCH=JOB+'/platform_resume_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
FILES=deploy.FILES+(
 'source/rl_training/rl_training/v11_platform_transition.py',
 'source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/mdp/v11_continuous.py',
 'source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/v11_continuous_env_cfg.py',
 'scripts/tools/test_v11_platform_transition.py',
)

def main():
 c=deploy.connect()
 try:
  info=json.loads(deploy.remote_python(c,f'''
import json,subprocess
from pathlib import Path
job=Path({JOB!r});root=job/'logs/rsl_rl/M20-V11-Platform-Foundation'
matches=list(root.glob('*v11_platform_credit_resume_20261117_140240'))
assert len(matches)==1,matches
run=matches[0]
models=[p for p in run.glob('model_*.pt') if p.stem.split('_')[-1].isdigit() and p.stat().st_size>1000000]
latest=max(models,key=lambda p:int(p.stem.split('_')[-1]))
active=[]
for cid in subprocess.check_output(['docker','ps','-q'],text=True).split():
 d=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
 if {JOB!r} in ' '.join(d['Config'].get('Cmd',[])): active.append(cid)
assert len(active)<=1,active
print(json.dumps(dict(run=str(run),checkpoint=str(latest),iteration=int(latest.stem.split('_')[-1]),active=active)))
''').strip().splitlines()[-1])
  iteration=info['iteration']
  assert iteration<30000,info
  s=c.open_sftp();s.mkdir(PATCH);s.mkdir(PATCH+'/before')
  manifest=[]
  for rel in FILES:
   data=(ROOT/rel).read_bytes();target=RELEASE+'/'+rel
   with s.open(target,'rb') as f:old=f.read()
   with s.open(PATCH+'/before/'+rel.replace('/','__'),'wb') as f:f.write(old)
   with s.open(PATCH+'/'+rel.replace('/','__'),'wb') as f:f.write(data)
   manifest.append(dict(path=rel,sha256=hashlib.sha256(data).hexdigest()))
  with s.open(PATCH+'/manifest.json','w') as f:f.write(json.dumps(manifest,indent=2))
  s.close()
  # A running Python process has already imported its code. Stop it before
  # updating the shared release to avoid mixing modules across versions.
  if info['active']:
   deploy.remote_python(c,f"import subprocess; subprocess.run(['docker','stop','--time','20',{info['active'][0]!r}],check=True)",timeout=90)
  s=c.open_sftp()
  for item in manifest:
   rel=item['path'];data=(ROOT/rel).read_bytes()
   with s.open(RELEASE+'/'+rel,'wb') as f:f.write(data)
   with s.open(RELEASE+'/'+rel,'rb') as f:assert hashlib.sha256(f.read()).hexdigest()==item['sha256']
  s.close()
  deploy.PATCH=PATCH
  deploy.validate(c)
  run_name='v11_platform_skill_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
  wrapper=f'''import os,sys,runpy\nfrom pathlib import Path\njob=Path({JOB!r});release=Path({RELEASE!r});os.chdir(job)\nsource=str(release/'source/rl_training');sys.path.insert(0,source)\nos.environ['PYTHONPATH']=source+os.pathsep+os.environ.get('PYTHONPATH','')\nos.environ['PYTHONUNBUFFERED']='1'\nscript=release/'scripts/reinforcement_learning/rsl_rl/train.py';sys.path.insert(0,str(script.parent))\nsys.argv=[str(script),'--task','M20-HighPlatform-V11-Foundation-v0','--headless','--device','cuda:0','--seed','42','--num_envs','8192','--max_iterations',{str(30000-iteration)!r},'--resume','--load_run',{Path(info['run']).name!r},'--checkpoint',{Path(info['checkpoint']).name!r},'--run_name',{run_name!r}]\nrunpy.run_path(str(script),run_name='__main__')\n'''
  s=c.open_sftp()
  with s.open(PATCH+'/launch.py','w') as f:f.write(wrapper)
  s.close()
  launch=json.loads(deploy.remote_python(c,f'''
import json,subprocess
from pathlib import Path
patch=Path({PATCH!r})
with (patch/'training.log').open('xb') as f:
 p=subprocess.Popen(['bash',{deploy.BASE+'/run_m20_docker_v3.sh'!r},'python',str(patch/'launch.py')],stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
data=dict(patch=str(patch),run_name={run_name!r},checkpoint={info['checkpoint']!r},iteration={iteration},pid=p.pid)
(patch/'resume.json').write_text(json.dumps(data,indent=2));print(json.dumps(data))
''').strip().splitlines()[-1])
  print('LAUNCHED',json.dumps(launch),flush=True)
  status=deploy.remote_python(c,f'''
import subprocess,json,time
from pathlib import Path
patch=Path({PATCH!r});root=Path({JOB!r})/'logs/rsl_rl/M20-V11-Platform-Foundation';name={run_name!r}
for attempt in range(100):
 for cid in subprocess.check_output(['docker','ps','-aq'],text=True).split():
  d=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
  if str(patch/'launch.py') in ' '.join(d['Config'].get('Cmd',[])):
   log=subprocess.run(['docker','logs',cid],capture_output=True,text=True);text=log.stdout+'\\n'+log.stderr
   if 'Traceback' in text:raise RuntimeError(text[-6000:])
   if 'Learning iteration' in text:
    print('TRAINING_VERIFIED',d['Name'],text[-2000:]);raise SystemExit(0)
 time.sleep(5)
raise RuntimeError('training iteration not observed')
''',timeout=580)
  print(status,flush=True)
 finally:c.close()

if __name__=='__main__':main()
