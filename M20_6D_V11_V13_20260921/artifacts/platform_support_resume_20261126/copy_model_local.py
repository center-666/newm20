import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'artifacts/stair_ascent_transfer_resume_20261125'))
import deploy_resume as d
rec=json.loads((Path(__file__).parent/'deployment.json').read_text(encoding='utf-8-sig'));iteration=89800;run=rec['launch']['run_dir']
remote={'checkpoint':run+f'/model_{iteration}.pt','env':run+'/params/env.yaml','agent':run+'/params/agent.yaml'}
bundle=ROOT/'M20_V11_HighPlatform_50_80cm_rough5cm_resume'/'sim2sim_artifacts'/f'model_platform_support_{iteration}_20261127';bundle.mkdir(parents=True,exist_ok=False)
c=d.connect()
try:
 s=c.open_sftp();manifest={}
 try:
  for key,path in remote.items():
   name={'checkpoint':'checkpoint.pt','env':'env.yaml','agent':'agent.yaml'}[key];tmp=bundle/(name+'.part');s.get(path,str(tmp));tmp.replace(bundle/name);manifest[name]=hashlib.sha256((bundle/name).read_bytes()).hexdigest()
 finally:s.close()
 check=f'''import hashlib,json
from pathlib import Path
run=Path({run!r});it={iteration};files={{'checkpoint.pt':run/f'model_{{it}}.pt','env.yaml':run/'params/env.yaml','agent.yaml':run/'params/agent.yaml'}}
print(json.dumps({{k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in files.items()}}))'''
 expected=d.remote_json(c,check);assert expected==manifest,(expected,manifest)
finally:c.close()
prov={'iteration':iteration,'source_run':run,'checkpoint_sha256':manifest['checkpoint.pt'],'env_sha256':manifest['env.yaml'],'agent_sha256':manifest['agent.yaml'],'resume_source_training':'platform_support_heading_resume10000_20261126','stopped_container':'zxmulu-m20-python-20261126-122245-497367'}
(bundle/'provenance.json').write_text(json.dumps(prov,indent=2),encoding='utf8')
print(json.dumps({'bundle':str(bundle),'files':manifest,'provenance':prov},indent=2))
