import getpass,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'artifacts/stair_ascent_transfer_resume_20261125'))
import deploy_resume as d
rec=json.loads((Path(__file__).parent/'deployment.json').read_text(encoding='utf-8-sig'));c=d.connect()
try:
 code=f'''import json,subprocess,hashlib
from pathlib import Path
job=Path({rec['job']!r});run=Path({rec['launch']['run_dir']!r})
models=sorted(run.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[-1]));assert models
containers=[json.loads(x) for x in subprocess.check_output(['docker','ps','--format','{{{{json .}}}}']).decode().splitlines()]
assert containers
print('BEFORE_STOP',json.dumps(dict(models=[str(p) for p in models[-3:]],containers=containers)))
name=containers[0]['Names'];subprocess.check_call(['docker','stop',name])
assert not any(x['Names']==name for x in [json.loads(y) for y in subprocess.check_output(['docker','ps','--format','{{{{json .}}}}']).decode().splitlines()])
print(json.dumps(dict(stopped=name,checkpoint=str(models[-1]),iteration=int(models[-1].stem.split('_')[-1]),sha256=hashlib.sha256(models[-1].read_bytes()).hexdigest(),run=str(run),config_files=[str(p) for p in (run/'params').glob('*.yaml')],status='STOPPED')))'''
 print(json.dumps(d.remote_json(c,code,timeout=300),indent=2))
finally:c.close()
