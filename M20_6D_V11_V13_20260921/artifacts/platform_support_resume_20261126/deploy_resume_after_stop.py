import base64,getpass,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];ART=Path(__file__).parent;sys.path.insert(0,str(ROOT/'artifacts/stair_ascent_transfer_resume_20261125'))
import deploy_resume as d
NAME='platform_support_heading_resume89800_to99800_20261127';JOB=d.BASE+'/onepolicy_jobs/'+NAME;RELEASE=d.BASE+'/onepolicy_releases/stair_b1_stance_credit_resume73600_to74000_20261125';MODEL=ROOT.parent/'M20_V11_HighPlatform_50_80cm_rough5cm_resume/sim2sim_artifacts/model_platform_support_89800_20261127/checkpoint.pt';IT=89800;TARGET=99800
FILES=['source/rl_training/rl_training/v11_high_platform.py','source/rl_training/rl_training/v11_high_platform_core.py','source/rl_training/rl_training/v11_high_platform_cfg.py','source/rl_training/rl_training/v11_platform_training_env.py']
expected={'source/rl_training/rl_training/v11_high_platform.py':'cf83d2dd0d5118fd51513312408e6e0f64c7c53762911931605165214e2a1376','source/rl_training/rl_training/v11_high_platform_core.py':'5b1437e16d9ea008ee95167501250853928a89223cb2fc69d36c1a2e4e57ff93','source/rl_training/rl_training/v11_high_platform_cfg.py':'04593eb7e0e1b5c3a4babe13427515e758f884d5e080f23c922686320dd3a81c','source/rl_training/rl_training/v11_platform_training_env.py':'86ea68035e1bbaf39b34b3498d3ca52cd476d2a1ac9db0cd5e37459e0e9b0706'}
sha=hashlib.sha256(MODEL.read_bytes()).hexdigest();assert sha=='7e4cfa933b89e0c4bb5cb0b83180ddd328a5637e0ef7cb3fd72abd235f0d581e'
c=d.connect()
try:
 stage=f'''from pathlib import Path
import json,hashlib,subprocess
base=Path({d.BASE!r});job=Path({JOB!r});release=Path({RELEASE!r});oldname='zxmulu-m20-python-20261126-122245-497367'
assert not job.exists() and release.is_dir()
allc=[json.loads(x) for x in subprocess.check_output(['docker','ps','-a','--format','{{{{json .}}}}']).decode().splitlines()]
old=[x for x in allc if x['Names']==oldname];assert old and old[0]['State']=='exited',old
hashes={{p:hashlib.sha256((release/p).read_bytes()).hexdigest() for p in {FILES!r}}}
assert hashes=={expected!r},hashes
job.mkdir(parents=True);dst=job/'logs/rsl_rl/M20-V11-Platform-Foundation/resume_source';dst.mkdir(parents=True)
print(json.dumps(dict(status='STAGED',job=str(job),source_hashes=hashes)))'''
 stage_result=d.remote_json(c,stage);s=c.open_sftp()
 try:
  remote=JOB+'/logs/rsl_rl/M20-V11-Platform-Foundation/resume_source/model_89800.pt';f=s.open(remote,'wb');f.write(MODEL.read_bytes());f.close()
  assert hashlib.sha256(s.open(remote,'rb').read()).hexdigest()==sha
 finally:s.close()
 launch=f'''import os,runpy,sys,hashlib,json
from pathlib import Path
job=Path({JOB!r});release=Path({RELEASE!r});os.chdir(job);src=str(release/'source/rl_training');sys.path.insert(0,src);os.environ['PYTHONPATH']=src+os.pathsep+os.environ.get('PYTHONPATH','');os.environ['PYTHONUNBUFFERED']='1';os.environ['PYTHONDONTWRITEBYTECODE']='1';ck=job/'logs/rsl_rl/M20-V11-Platform-Foundation/resume_source/model_89800.pt';assert hashlib.sha256(ck.read_bytes()).hexdigest()=={sha!r};script=release/'scripts/reinforcement_learning/rsl_rl/train.py';sys.path.insert(0,str(script.parent));sys.argv=[str(script),'--task','M20-HighPlatform-V11-Foundation-v0','--headless','--device','cuda:0','--seed','42','--num_envs','8192','--max_iterations','10000','--resume','--load_run','resume_source','--checkpoint',ck.name,'--run_name',{NAME!r}];print('VERIFIED_RESUME',json.dumps(dict(checkpoint=str(ck),iteration={IT},target={TARGET})),flush=True);runpy.run_path(str(script),run_name='__main__')'''
 s=c.open_sftp();f=s.open(JOB+'/launch.py','w');f.write(launch);f.close();s.close();cmd=['bash',d.BASE+'/run_m20_docker_v3.sh','python',JOB+'/launch.py']
 watch=f'''from pathlib import Path
import json,re,subprocess,time
job=Path({JOB!r});p=subprocess.Popen({cmd!r},cwd=job,stdout=(job/'training.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True);deadline=time.time()+1200;last=None
while time.time()<deadline:
 text=(job/'training.log').read_text(errors='replace') if (job/'training.log').exists() else '';hits=re.findall(r'Learning iteration\\s+(\\d+)/(\\d+)',text)
 if hits:
  last=tuple(map(int,hits[-1]));
  if last[0]>={IT+1}:break
 time.sleep(5)
assert last and last[0]>={IT+1},(p.poll(),(job/'training.log').read_text(errors='replace')[-6000:])
root=job/'logs/rsl_rl/M20-V11-Platform-Foundation';runs=list(root.glob('*_{NAME}'));assert len(runs)==1,runs
run=runs[0];view=Path({d.VIEW!r});view.mkdir(parents=True,exist_ok=True);alias=view/{NAME!r}
if not alias.exists():alias.symlink_to(run,target_is_directory=True)
print(json.dumps(dict(status='TRAINING_RUNNING',pid=p.pid,iteration=last[0],target=last[1],run_dir=str(run),tensorboard_alias=str(alias))))'''
 launched=d.remote_json(c,watch,timeout=1300)
 record={'name':NAME,'job':JOB,'release':RELEASE,'resume_checkpoint':str(MODEL),'resume_iteration':IT,'resume_sha256':sha,'target_iteration':TARGET,'planned_updates':10000,'num_envs':8192,'task':'M20-HighPlatform-V11-Foundation-v0','source_hashes':expected,'stage':stage_result,'launch':launched,'tensorboard':{'url':'http://127.0.0.1:16006/#scalars','alias':launched['tensorboard_alias']}}
 s=c.open_sftp();f=s.open(JOB+'/deployment.json','w');f.write(json.dumps(record,indent=2));f.close();s.close()
finally:c.close()
(ART/'deployment_resume.json').write_text(json.dumps(record,indent=2),encoding='utf8');print(json.dumps(record,indent=2))
