import base64,getpass,hashlib,json,subprocess,time
from pathlib import Path
import paramiko
ROOT=Path(__file__).resolve().parents[2]; BASE='/mnt/afs2/zxmulu/isaac'; RELEASE=BASE+'/onepolicy_releases/stair_b1_stance_credit_resume73600_to74000_20261125'; OLD=BASE+'/onepolicy_jobs/stair_rear_reach15_resume_to85999_20261126'; NAME='platform_support_heading_resume10000_20261126'; JOB=BASE+'/onepolicy_jobs/'+NAME; VIEW=BASE+'/onepolicy_jobs/v11_platform_global4_20261116_203411/tensorboard_view'; TASK='M20-HighPlatform-V11-Foundation-v0'
FILES=('source/rl_training/rl_training/v11_high_platform.py','source/rl_training/rl_training/v11_high_platform_core.py','source/rl_training/rl_training/v11_high_platform_cfg.py','source/rl_training/rl_training/v11_platform_training_env.py')
def connect():
 c=paramiko.SSHClient();c.load_system_host_keys();c.connect('10.12.92.139',port=2222,username='root',key_filename=str(ROOT.parent.parent/'zhongxin'),passphrase=getpass.getpass('SSH key passphrase: '),look_for_keys=False,allow_agent=False,timeout=20);return c
def rjson(c,code,timeout=1800):
 e=base64.b64encode(code.encode()).decode();cmd="python3 -c 'import base64;exec(base64.b64decode(\""+e+"\"))'";_,o,er=c.exec_command(cmd,timeout=timeout);out=o.read().decode(errors='replace');err=er.read().decode(errors='replace');
 if o.channel.recv_exit_status():raise RuntimeError(out+'\n'+err)
 return json.loads(out.strip().splitlines()[-1])
def main():
 payload={p:(ROOT/p).read_bytes() for p in FILES};[compile(b,p,'exec') for p,b in payload.items()];c=connect()
 try:
  stage=f'''from pathlib import Path
import json,hashlib,subprocess,shutil
base=Path({BASE!r});old=Path({OLD!r});job=Path({JOB!r});release=base/'onepolicy_releases/stair_b1_stance_credit_resume73600_to74000_20261125'
assert old.is_dir() and release.is_dir() and not job.exists()
r=json.loads(subprocess.check_output(['docker','ps','--format','{{{{json .}}}}']).decode().splitlines()[0]);name=r['Names'];assert name.startswith('zxmulu-m20-python')
subprocess.check_call(['docker','stop',name])
models=list((old/'logs/rsl_rl/M20-V11-Platform-Foundation').glob('*/model_*.pt'));ck=max(models,key=lambda p:int(p.stem.split('_')[-1]));it=int(ck.stem.split('_')[-1]);sha=hashlib.sha256(ck.read_bytes()).hexdigest();job.mkdir(parents=True);(job/'source_before').mkdir();(job/'source_snapshot').mkdir();dest=job/'logs/rsl_rl/M20-V11-Platform-Foundation/resume_source';dest.mkdir(parents=True);shutil.copy2(ck,dest/ck.name)
print(json.dumps(dict(checkpoint=str(ck),iteration=it,sha256=sha,container=name)))'''
  rec=rjson(c,stage)
  s=c.open_sftp()
  try:
   mani=[]
   for p,b in payload.items():
    rp=RELEASE+'/'+p;before=s.open(rp,'rb').read();
    for d,x in [('source_before',before),('source_snapshot',b)]:
     f=s.open(JOB+'/'+d+'/'+p.replace('/','__'),'wb');f.write(x);f.close()
    f=s.open(rp+'.upload','wb');f.write(b);f.close();s.posix_rename(rp+'.upload',rp);assert s.open(rp,'rb').read()==b;mani.append({'path':p,'before_sha256':hashlib.sha256(before).hexdigest(),'after_sha256':hashlib.sha256(b).hexdigest()})
  finally:s.close()
  it=rec['iteration'];target=it+10000
  launch=f'''import os,runpy,sys,hashlib,json
from pathlib import Path
job=Path({JOB!r});release=Path({RELEASE!r});os.chdir(job);src=str(release/'source/rl_training');sys.path.insert(0,src);os.environ['PYTHONPATH']=src+os.pathsep+os.environ.get('PYTHONPATH','');os.environ['PYTHONUNBUFFERED']='1';os.environ['PYTHONDONTWRITEBYTECODE']='1';ck=job/'logs/rsl_rl/M20-V11-Platform-Foundation/resume_source/model_{it}.pt';assert hashlib.sha256(ck.read_bytes()).hexdigest()=={rec['sha256']!r};script=release/'scripts/reinforcement_learning/rsl_rl/train.py';sys.path.insert(0,str(script.parent));sys.argv=[str(script),'--task',{TASK!r},'--headless','--device','cuda:0','--seed','42','--num_envs','8192','--max_iterations','10000','--resume','--load_run','resume_source','--checkpoint',ck.name,'--run_name',{NAME!r}];print('VERIFIED_RESUME',json.dumps(dict(iteration={it},target={target})),flush=True);runpy.run_path(str(script),run_name='__main__')'''
  s=c.open_sftp();f=s.open(JOB+'/launch.py','w');f.write(launch);f.close();s.close();cmd=['bash',BASE+'/run_m20_docker_v3.sh','python',JOB+'/launch.py']
  code=f'''from pathlib import Path
import re,subprocess,time,json
job=Path({JOB!r});p=subprocess.Popen({cmd!r},cwd=job,stdout=(job/'training.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True);deadline=time.time()+900;last=None
while time.time()<deadline:
 t=(job/'training.log').read_text(errors='replace');h=re.findall(r'Learning iteration\\s+(\\d+)/(\\d+)',t)
 if h:
  last=tuple(map(int,h[-1]));
  if last[0]>={it+1}:break
 time.sleep(5)
assert last and last[0]>={it+1},last
runroot=job/'logs/rsl_rl/M20-V11-Platform-Foundation';run=list(runroot.glob('*_{NAME}'))[0];view=Path({VIEW!r});view.mkdir(parents=True,exist_ok=True);alias=view/{NAME!r}
if not alias.exists():alias.symlink_to(run,target_is_directory=True)
print(json.dumps(dict(status='TRAINING_RUNNING',pid=p.pid,iteration=last[0],target=last[1],run_dir=str(run),alias=str(alias))))'''
  launchres=rjson(c,code,timeout=1100);out=dict(name=NAME,job=JOB,release=RELEASE,resume=rec,target=target,source_manifest=mani,launch=launchres,tensorboard='http://127.0.0.1:16006/#scalars')
 finally:c.close()
 (Path(__file__).parent/'deployment.json').write_text(json.dumps(out,indent=2),encoding='utf8');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
