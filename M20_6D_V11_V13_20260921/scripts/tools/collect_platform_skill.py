"""Collect a completed checkpoint and expose the new TensorBoard run."""
import hashlib,json
from pathlib import Path
import resume_platform_credit as deploy

NAME='v11_platform_skill_20261117_190252'
PROJECT=deploy.ROOT.parent/'M20_V11_HighPlatform_50_80cm_rough5cm_resume'

def main():
 c=deploy.connect()
 try:
  data=json.loads(deploy.remote_python(c,f'''
import json
from pathlib import Path
job=Path({deploy.JOB!r});root=job/'logs/rsl_rl/M20-V11-Platform-Foundation'
runs=list(root.glob('*'+{NAME!r}));assert len(runs)==1,runs
run=runs[0];models=[p for p in run.glob('model_*.pt') if p.stem.split('_')[-1].isdigit() and p.stat().st_size>1000000]
assert models,run
latest=max(models,key=lambda p:int(p.stem.split('_')[-1]))
view=job/'tensorboard_view';view.mkdir(exist_ok=True);link=view/'high_platform_skill_latest'
if not link.exists() and not link.is_symlink():link.symlink_to(run,target_is_directory=True)
assert link.resolve()==run.resolve()
print(json.dumps(dict(run=str(run),checkpoint=latest.name,iteration=int(latest.stem.split('_')[-1]))))
''').strip().splitlines()[-1])
  dest=PROJECT/'sim2sim_artifacts'/('model_v11_skill_'+str(data['iteration']))
  dest.mkdir(exist_ok=True);s=c.open_sftp();files={}
  for remote,name in [(data['checkpoint'],'checkpoint.pt'),('params/env.yaml','env.yaml'),('params/agent.yaml','agent.yaml')]:
   with s.open(data['run']+'/'+remote,'rb') as f:blob=f.read()
   (dest/name).write_bytes(blob);digest=hashlib.sha256(blob).hexdigest()
   assert hashlib.sha256((dest/name).read_bytes()).hexdigest()==digest
   files[name]=dict(sha256=digest,bytes=len(blob))
  s.close()
  (dest/'provenance.json').write_text(json.dumps(dict(**data,files=files),indent=2),encoding='utf8')
  print('LOCAL_BUNDLE',dest,'ITERATION',data['iteration'])
 finally:c.close()

if __name__=='__main__':main()
