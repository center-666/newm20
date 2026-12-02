import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'artifacts/stair_ascent_transfer_resume_20261125'));import deploy_resume as d
rec=json.loads((ROOT/'artifacts/platform_support_resume_20261126/deployment_resume.json').read_text(encoding='utf-8-sig'));c=d.connect()
try:
 code=f'''from pathlib import Path
import json,re,subprocess
job=Path({rec['job']!r})
run=Path({rec['launch']['run_dir']!r})
text=(job/'training.log').read_text(errors='replace')
hits=re.findall(r'Learning iteration\\s+(\\d+)/(\\d+)',text)
models=sorted(run.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[-1]))
containers=[json.loads(x) for x in subprocess.check_output(['docker','ps','--format','{{{{json .}}}}']).decode().splitlines()]
print(json.dumps(dict(iteration=hits[-1] if hits else None,checkpoint=models[-1].name if models else None,containers=[x['Names'] for x in containers])))'''
 print(json.dumps(d.remote_json(c,code),indent=2))
finally:c.close()
