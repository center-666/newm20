import getpass,hashlib,json,re,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];ART=Path(__file__).parent;sys.path.insert(0,str(ROOT/'artifacts/stair_ascent_transfer_resume_20261125'))
import deploy_resume as d
oldrec=json.loads((ART/'deployment.json').read_text(encoding='utf-8-sig'))
client=d.connect();job=oldrec['job'];run=oldrec['launch']['run_dir'];release=oldrec['release'];old_target=oldrec['target'];launcher_pid=oldrec['launch']['pid']
def check_current():
 code=f'''import json,re,subprocess
from pathlib import Path
job=Path({job!r});run=Path({run!r});pid={launcher_pid}
log=(job/'training.log').read_text(errors='replace');hits=re.findall(r'Learning iteration\\s+(\\d+)/(\\d+)',log)
proc=subprocess.run(['ps','-p',str(pid),'-o','stat='],capture_output=True,text=True).stdout.strip()
models=sorted(run.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[-1]))
print(json.dumps(dict(step=int(hits[-1][0]) if hits else None,total=int(hits[-1][1]) if hits else None,process=proc,models=[p.name for p in models[-3:]],tail=log[-300:])))'''
 return d.remote_json(client,code)
try:
 stable=0
 while True:
  current=check_current();print('CURRENT_RUN '+json.dumps(current),flush=True)
  if current['step'] is not None and current['step']>=old_target-1 and not current['process']:
   stable+=1
   if stable>=2:break
  else:stable=0
  time.sleep(60)
 # Select and archive the final available checkpoint locally.
 cpname=current['models'][-1];iteration=int(cpname.split('_')[1].split('.')[0]);remote_cp=run+'/'.join([]) if False else run+'/'+cpname
 local_cp=ART/cpname;tmp=ART/(cpname+'.part');sftp=client.open_sftp();sftp.get(remote_cp,str(tmp));sftp.close();tmp.replace(local_cp)
 sha=hashlib.sha256(local_cp.read_bytes()).hexdigest()
 # Copy the run configuration alongside the model for provenance.
 sftp=client.open_sftp()
 for name in ('env.yaml','agent.yaml'):
  try:sftp.get(run+'/'+name,str(ART/(name.replace('.yaml','_final.yaml'))))
  except OSError:pass
 sftp.close()
 oldrec['completed_step']=current['step'];oldrec['final_checkpoint']={'server':remote_cp,'local':str(local_cp),'iteration':iteration,'sha256':sha,'bytes':local_cp.stat().st_size}
 (ART/'deployment.json').write_text(json.dumps(oldrec,indent=2),encoding='utf8')
 # Stage a separate continuation job without touching or deleting earlier records.
 nextname=f'platform_support_heading_resume{iteration}_plus10000_20261127';nextjob=d.BASE+'/onepolicy_jobs/'+nextname
 stage=f'''from pathlib import Path
import hashlib,json,shutil
base=Path({d.BASE!r});job=Path({nextjob!r});release=Path({release!r});src=Path({remote_cp!r});dst=job/'logs/rsl_rl/M20-V11-Platform-Foundation/resume_source'
assert release.is_dir() and src.is_file() and not job.exists()
job.mkdir(parents=True);dst.mkdir(parents=True);shutil.copy2(src,dst/src.name);sha=hashlib.sha256((dst/src.name).read_bytes()).hexdigest();assert sha=={sha!r}
print(json.dumps(dict(job=str(job),checkpoint=str(dst/src.name),sha256=sha,iteration={iteration})))'''
 staged=d.remote_json(client,stage)
 next_target=iteration+10000
 launch=f'''import os,runpy,sys,hashlib,json
from pathlib import Path
job=Path({nextjob!r});release=Path({release!r});os.chdir(job);src=str(release/'source/rl_training');sys.path.insert(0,src);os.environ['PYTHONPATH']=src+os.pathsep+os.environ.get('PYTHONPATH','');os.environ['PYTHONUNBUFFERED']='1';os.environ['PYTHONDONTWRITEBYTECODE']='1';ck=job/'logs/rsl_rl/M20-V11-Platform-Foundation/resume_source/{cpname}';assert hashlib.sha256(ck.read_bytes()).hexdigest()=={sha!r};script=release/'scripts/reinforcement_learning/rsl_rl/train.py';sys.path.insert(0,str(script.parent));sys.argv=[str(script),'--task',{oldrec['resume'].get('task','M20-HighPlatform-V11-Foundation-v0')!r},'--headless','--device','cuda:0','--seed','42','--num_envs','8192','--max_iterations','10000','--resume','--load_run','resume_source','--checkpoint',ck.name,'--run_name',{nextname!r}];print('VERIFIED_RESUME',json.dumps(dict(checkpoint=str(ck),iteration={iteration},target={next_target})),flush=True);runpy.run_path(str(script),run_name='__main__')'''
 sftp=client.open_sftp();f=sftp.open(nextjob+'/launch.py','w');f.write(launch);f.close();sftp.close()
 command=['bash',d.BASE+'/run_m20_docker_v3.sh','python',nextjob+'/launch.py']
 watch=f'''from pathlib import Path
import json,re,subprocess,time
job=Path({nextjob!r});p=subprocess.Popen({command!r},cwd=job,stdout=(job/'training.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True);deadline=time.time()+900;last=None
while time.time()<deadline:
 text=(job/'training.log').read_text(errors='replace') if (job/'training.log').exists() else '';hits=re.findall(r'Learning iteration\\s+(\\d+)/(\\d+)',text)
 if hits:
  last=tuple(map(int,hits[-1]));
  if last[0]>={iteration+1}:break
 time.sleep(5)
assert last and last[0]>={iteration+1},(p.poll(),last)
root=job/'logs/rsl_rl/M20-V11-Platform-Foundation';runs=list(root.glob('*_{nextname}'));assert len(runs)==1,runs
run=runs[0];view=Path({d.VIEW!r});view.mkdir(parents=True,exist_ok=True);alias=view/{nextname!r}
if not alias.exists():alias.symlink_to(run,target_is_directory=True)
print(json.dumps(dict(status='TRAINING_RUNNING',pid=p.pid,iteration=last[0],target=last[1],run_dir=str(run),tensorboard_alias=str(alias))))'''
 started=d.remote_json(client,watch,timeout=1100)
 nextrec={'name':nextname,'job':nextjob,'release':release,'source_checkpoint':oldrec['final_checkpoint'],'resume':staged,'target':next_target,'planned_updates':10000,'num_envs':8192,'task':'M20-HighPlatform-V11-Foundation-v0','launch':started,'tensorboard':{'url':'http://127.0.0.1:16006/#scalars','alias':started['tensorboard_alias']}}
 sftp=client.open_sftp();f=sftp.open(nextjob+'/deployment.json','w');f.write(json.dumps(nextrec,indent=2));f.close();sftp.close()
 (ART/'deployment_next.json').write_text(json.dumps(nextrec,indent=2),encoding='utf8');print('NEXT_RUN '+json.dumps(nextrec,indent=2),flush=True)
finally:client.close()
