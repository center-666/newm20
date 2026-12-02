import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'artifacts/stair_ascent_transfer_resume_20261125'));import deploy_resume as d
rec=json.loads((ROOT/'artifacts/platform_support_resume_20261126/deployment_resume.json').read_text(encoding='utf-8-sig'));c=d.connect()
try:
 code=f'''from pathlib import Path
import json,hashlib,re
job=Path({rec['job']!r});run=Path({rec['launch']['run_dir']!r});text=(job/'training.log').read_text(errors='replace');hits=re.findall(r'Learning iteration\\s+(\\d+)/(\\d+)',text);models=sorted(run.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[-1]));assert models
p=models[-1];print(json.dumps(dict(iteration=int(p.stem.split('_')[-1]),checkpoint=str(p),checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),env=str(run/'params/env.yaml'),agent=str(run/'params/agent.yaml'),latest_log_iteration=hits[-1] if hits else None)))'''
 info=d.remote_json(c,code)
 bundle=ROOT.parent/'M20_V11_HighPlatform_50_80cm_rough5cm_resume'/'sim2sim_artifacts'/f"model_platform_support_{info['iteration']}_20261127"
 bundle.mkdir(parents=True,exist_ok=False);s=c.open_sftp();manifest={}
 try:
  for name,key in [('checkpoint.pt','checkpoint'),('env.yaml','env'),('agent.yaml','agent')]:
   tmp=bundle/(name+'.part');s.get(info[key],str(tmp));tmp.replace(bundle/name);manifest[name]=hashlib.sha256((bundle/name).read_bytes()).hexdigest()
  remote={name:hashlib.sha256(s.open(info[key],'rb').read()).hexdigest() for name,key in [('checkpoint.pt','checkpoint'),('env.yaml','env'),('agent.yaml','agent')]}
  assert remote==manifest,(remote,manifest)
 finally:s.close()
 provenance={'iteration':info['iteration'],'latest_log_iteration':info['latest_log_iteration'],'server_checkpoint':info['checkpoint'],'source_run':rec['launch']['run_dir'],'sha256':manifest}
 (bundle/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf8')
 print(json.dumps({'bundle':str(bundle),'iteration':info['iteration'],'latest_log_iteration':info['latest_log_iteration'],'sha256':manifest},indent=2))
finally:c.close()
