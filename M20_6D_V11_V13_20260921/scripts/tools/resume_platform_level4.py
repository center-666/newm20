"""Sync audited gate/metrics edits, then resume the verified original job."""
from pathlib import Path
import getpass,json,hashlib,datetime,sys
import paramiko
ROOT=Path(__file__).resolve().parents[2]
BASE='/mnt/afs2/zxmulu/isaac'
JOB=BASE+'/onepolicy_jobs/v11_platform_8192_20261116_171835'
REL=BASE+'/onepolicy_releases/m20_v11_6d_20260921'
OLD_RUN='2026-11-16_09-20-23_v11_platform_fresh'
CLIENT=paramiko.SSHClient();CLIENT.load_host_keys(str(Path.home()/'.ssh/known_hosts'))
CLIENT.connect('10.12.92.139',port=2222,username='root',key_filename='C:/Users/zhongxin/shixidoc/zhongxin',
 passphrase=getpass.getpass('SSH key passphrase: '),look_for_keys=False,allow_agent=False,timeout=15)
S=CLIENT.open_sftp()
def run(code):
 _,o,e=CLIENT.exec_command("python3 - <<'PY'\n"+code+'\nPY',timeout=120)
 result=o.read().decode();error=e.read().decode();assert o.channel.recv_exit_status()==0,result+error
 print(result,error,flush=True);return result
try:
 if sys.argv[1]=='sync':
  patch=JOB+'/resume_level4_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S');S.mkdir(patch)
  paths=['source/rl_training/rl_training/'+n for n in ('v11_high_platform.py','v11_high_platform_cfg.py','v11_platform_training_env.py','v11_stair_episode_metrics.py','v11_platform_transition.py')]
  paths+=['scripts/tools/smoke_v11_platform_foundation.py']
  manifest=[]
  for name in paths:
   data=(ROOT/name).read_bytes()
   try:
    with S.open(REL+'/'+name,'rb') as f:old=f.read()
    with S.open(patch+'/'+Path(name).name+'.before','wb') as f:f.write(old)
   except FileNotFoundError:pass
   with S.open(REL+'/'+name,'wb') as f:f.write(data)
   manifest.append(dict(path=name,sha256=hashlib.sha256(data).hexdigest()))
  record=dict(job=JOB,release=REL,patch=patch,files=manifest)
  with S.open(patch+'/manifest.json','w') as f:f.write(json.dumps(record,indent=2))
  (ROOT/'resume_level4.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
  print(patch,flush=True)
 elif sys.argv[1]=='launch':
  record=json.loads((ROOT/'resume_level4.json').read_text());patch=record['patch']
  code=f'''
from pathlib import Path
import json,subprocess,time
job=Path({JOB!r});patch=Path({patch!r});rel=Path({REL!r})
container='0f7ec1bf5155'
d=json.loads(subprocess.check_output(['docker','inspect',container]))[0]
assert str(job) in ' '.join(d['Config']['Cmd']),d['Config']['Cmd']
old=job/'logs/rsl_rl/M20-V11-Platform-Foundation'/{OLD_RUN!r}
models=sorted(old.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[1]))
assert models and models[-1].stat().st_size>1000000
checkpoint=models[-1];iteration=int(checkpoint.stem.split('_')[1])
assert iteration<30000
if d['State']['Running']:subprocess.run(['docker','stop','--time','20',container],check=True)
wrapper="""import os,sys,runpy,json,traceback
from pathlib import Path
job=Path({JOB!r});rel=Path({REL!r});patch=Path({patch!r})
os.chdir(job)
source=str(rel/'source/rl_training');sys.path.insert(0,source)
os.environ['PYTHONPATH']=source+os.pathsep+os.environ.get('PYTHONPATH','')
os.environ['PYTHONUNBUFFERED']='1'
script=rel/'scripts/reinforcement_learning/rsl_rl/train.py';sys.path.insert(0,str(script.parent))
sys.argv=[str(script),'--task','M20-HighPlatform-V11-Foundation-v0','--headless','--device','cuda:0','--seed','42','--num_envs','8192','--max_iterations',str(REMAINING),'--resume','--load_run',{OLD_RUN!r},'--checkpoint',CHECKPOINT,'--run_name','v11_platform_level4_resume']
try:runpy.run_path(str(script),run_name='__main__')
except BaseException as e:
 traceback.print_exc();(patch/'exit.json').write_text(json.dumps(dict(error=repr(e))));raise
""".replace('REMAINING',str(30000-iteration)).replace('CHECKPOINT',repr(checkpoint.name))
(patch/'launch.py').write_text(wrapper)
with (patch/'training.log').open('xb') as log:
 p=subprocess.Popen(['bash',{BASE+'/run_m20_docker_v3.sh'!r},'python',str(patch/'launch.py')],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
record=dict(job=str(job),patch=str(patch),checkpoint=str(checkpoint),iteration=iteration,remaining_iterations=30000-iteration,pid=p.pid,resume=True)
(patch/'resume.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
'''
  run(code)
 elif sys.argv[1]=='collect':
  record=json.loads((ROOT/'resume_level4.json').read_text());patch=record['patch']
  for name in ('resume.json','manifest.json'):
   with S.open(patch+'/'+name,'rb') as f:(ROOT/('level4_'+name)).write_bytes(f.read())
finally:S.close();CLIENT.close()
