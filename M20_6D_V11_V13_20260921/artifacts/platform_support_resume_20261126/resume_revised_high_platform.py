import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];ART=Path(__file__).parent;sys.path.insert(0,str(ROOT/'artifacts/stair_ascent_transfer_resume_20261125'));import deploy_resume as d
NAME='platform_pitch_reach15_resume93200_plus10000_20261127';JOB=d.BASE+'/onepolicy_jobs/'+NAME;RELEASE=d.BASE+'/onepolicy_releases/stair_b1_stance_credit_resume73600_to74000_20261125';SOURCE_RUN='/mnt/afs2/zxmulu/isaac/onepolicy_jobs/platform_support_heading_resume89800_to99800_20261127/logs/rsl_rl/M20-V11-Platform-Foundation/2026-11-27_03-04-23_platform_support_heading_resume89800_to99800_20261127';IT=93200;TARGET=103200;CK_SHA='98fc40bd469418555fed30b449e2fac092cbe059ae3a0763411599bfdc080050'
FILES=['source/rl_training/rl_training/v11_high_platform.py','source/rl_training/rl_training/v11_high_platform_core.py','source/rl_training/rl_training/v11_high_platform_cfg.py','source/rl_training/rl_training/v11_platform_training_env.py']
EXPECTED={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in FILES}
client=d.connect()
try:
 stage=f'''from pathlib import Path
import json,hashlib,subprocess,shutil
base=Path({d.BASE!r});job=Path({JOB!r});release=Path({RELEASE!r});source=Path({SOURCE_RUN!r});ck=source/'model_{IT}.pt'
assert not job.exists() and release.is_dir() and ck.is_file()
active=[json.loads(x)['Names'] for x in subprocess.check_output(['docker','ps','--format','{{{{json .}}}}']).decode().splitlines() if json.loads(x)['Names'].startswith('zxmulu-m20-python')]
assert not active,active
sha=hashlib.sha256(ck.read_bytes()).hexdigest();assert sha=={CK_SHA!r},sha
hashes={{p:hashlib.sha256((release/p).read_bytes()).hexdigest() for p in {FILES!r}}};assert hashes=={EXPECTED!r},hashes
job.mkdir(parents=True);(job/'source_before').mkdir();(job/'source_snapshot').mkdir();dest=job/'logs/rsl_rl/M20-V11-Platform-Foundation/resume_source';dest.mkdir(parents=True);shutil.copy2(ck,dest/ck.name)
assert hashlib.sha256((dest/ck.name).read_bytes()).hexdigest()==sha
print(json.dumps(dict(status='STAGED',checkpoint=str(dest/ck.name),sha256=sha,iteration={IT},source_hashes=hashes)))'''
 stage_result=d.remote_json(client,stage)
 # Isolated CPU tests already passed locally. Run the repository Isaac runtime smoke before launch.
 smoke=f'''import os,runpy,sys
from pathlib import Path
job=Path({JOB!r});release=Path({RELEASE!r});src=str(release/'source/rl_training');sys.path.insert(0,src);os.environ['PYTHONPATH']=src+os.pathsep+os.environ.get('PYTHONPATH','');os.environ['PYTHONUNBUFFERED']='1';script=release/'scripts/tools/smoke_v11_platform_foundation.py';sys.argv=[str(script),'--headless','--device','cuda:0','--output',str(job/'smoke.json')];runpy.run_path(str(script),run_name='__main__')'''
 sftp=client.open_sftp();f=sftp.open(JOB+'/smoke_launch.py','w');f.write(smoke);f.close()
 resume_smoke=f'''import os,runpy,sys
from pathlib import Path
job=Path({JOB!r});release=Path({RELEASE!r});os.chdir(job);src=str(release/'source/rl_training');sys.path.insert(0,src);os.environ['PYTHONPATH']=src+os.pathsep+os.environ.get('PYTHONPATH','');os.environ['PYTHONUNBUFFERED']='1';script=release/'scripts/reinforcement_learning/rsl_rl/train.py';sys.path.insert(0,str(script.parent));sys.argv=[str(script),'--task','M20-HighPlatform-V11-Foundation-v0','--headless','--device','cuda:0','--seed','42','--num_envs','16','--max_iterations','1','--resume','--load_run','resume_source','--checkpoint','model_{IT}.pt','--run_name','resume_config_smoke'];runpy.run_path(str(script),run_name='__main__')'''
 f=sftp.open(JOB+'/resume_smoke.py','w');f.write(resume_smoke);f.close()
 launch=f'''import os,runpy,sys,hashlib,json
from pathlib import Path
job=Path({JOB!r});release=Path({RELEASE!r});os.chdir(job);src=str(release/'source/rl_training');sys.path.insert(0,src);os.environ['PYTHONPATH']=src+os.pathsep+os.environ.get('PYTHONPATH','');os.environ['PYTHONUNBUFFERED']='1';os.environ['PYTHONDONTWRITEBYTECODE']='1';ck=job/'logs/rsl_rl/M20-V11-Platform-Foundation/resume_source/model_{IT}.pt';assert hashlib.sha256(ck.read_bytes()).hexdigest()=={CK_SHA!r};script=release/'scripts/reinforcement_learning/rsl_rl/train.py';sys.path.insert(0,str(script.parent));sys.argv=[str(script),'--task','M20-HighPlatform-V11-Foundation-v0','--headless','--device','cuda:0','--seed','42','--num_envs','8192','--max_iterations','10000','--resume','--load_run','resume_source','--checkpoint',ck.name,'--run_name',{NAME!r}];print('VERIFIED_RESUME',json.dumps(dict(checkpoint=str(ck),iteration={IT},target={TARGET})),flush=True);runpy.run_path(str(script),run_name='__main__')'''
 f=sftp.open(JOB+'/launch.py','w');f.write(launch);f.close();sftp.close()
 helper=d.BASE+'/run_m20_docker_v3.sh'
 # Config smoke checks the task, reward terms, network dimensions and old-terrain isolation.
 cmd=['bash',helper,'python',JOB+'/smoke_launch.py']
 code=f'''from pathlib import Path
import subprocess,json
job=Path({JOB!r});p=subprocess.run({cmd!r},cwd=job,stdout=(job/'smoke.log').open('w'),stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,timeout=1500);text=(job/'smoke.log').read_text(errors='replace');assert p.returncode==0,(p.returncode,text[-7000:]);report=json.loads((job/'smoke.json').read_text());assert report.get('status')=='PASS' and report.get('actor_dim')==63 and report.get('critic_dim')==568;print(json.dumps(dict(status='SMOKE_PASS',ppo_updates=report.get('ppo_updates'),actor_dim=report.get('actor_dim'),critic_dim=report.get('critic_dim'))))'''
 smoke_result=d.remote_json(client,code,timeout=1600)
 cmd=['bash',helper,'python',JOB+'/resume_smoke.py']
 code=f'''from pathlib import Path
import subprocess,re,json
job=Path({JOB!r});p=subprocess.run({cmd!r},cwd=job,stdout=(job/'resume_smoke.log').open('w'),stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,timeout=1200);text=(job/'resume_smoke.log').read_text(errors='replace');assert p.returncode==0,(p.returncode,text[-7000:]);assert 'Loading model checkpoint from:' in text,text[-5000:];assert re.search(r'Learning iteration\\s+93200/',text),text[-5000:];print(json.dumps(dict(status='RESUME_SMOKE_PASS',iteration={IT})))'''
 resume_result=d.remote_json(client,code,timeout=1300)
 cmd=['bash',helper,'python',JOB+'/launch.py']
 code=f'''from pathlib import Path
import json,re,subprocess,time
job=Path({JOB!r});p=subprocess.Popen({cmd!r},cwd=job,stdout=(job/'training.log').open('w'),stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True);deadline=time.time()+1200;last=None
while time.time()<deadline:
 text=(job/'training.log').read_text(errors='replace') if (job/'training.log').exists() else '';hits=re.findall(r'Learning iteration\\s+(\\d+)/(\\d+)',text)
 if hits:
  last=tuple(map(int,hits[-1]));
  if last[0]>={IT+1}:break
 time.sleep(5)
assert last and last[0]>={IT+1},(p.poll(),(job/'training.log').read_text(errors='replace')[-6000:])
root=job/'logs/rsl_rl/M20-V11-Platform-Foundation';runs=list(root.glob('*_{NAME}'));assert len(runs)==1,runs;run=runs[0];view=Path({d.VIEW!r});view.mkdir(parents=True,exist_ok=True);alias=view/{NAME!r}
if not alias.exists():alias.symlink_to(run,target_is_directory=True)
print(json.dumps(dict(status='TRAINING_RUNNING',pid=p.pid,iteration=last[0],target=last[1],run_dir=str(run),tensorboard_alias=str(alias))))'''
 started=d.remote_json(client,code,timeout=1250)
 record={'name':NAME,'job':JOB,'release':RELEASE,'source_run':SOURCE_RUN,'resume_iteration':IT,'checkpoint_sha256':CK_SHA,'target_iteration':TARGET,'planned_updates':10000,'num_envs':8192,'task':'M20-HighPlatform-V11-Foundation-v0','stage':stage_result,'source_hashes':EXPECTED,'smoke':smoke_result,'resume_smoke':resume_result,'launch':started,'tensorboard':{'url':'http://127.0.0.1:16006/#scalars','alias':started['tensorboard_alias']}}
 sftp=client.open_sftp();f=sftp.open(JOB+'/deployment.json','w');f.write(json.dumps(record,indent=2));f.close();sftp.close()
finally:client.close()
(ART/'deployment_current_resume.json').write_text(json.dumps(record,indent=2),encoding='utf8');print(json.dumps(record,indent=2))
