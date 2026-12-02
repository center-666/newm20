import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'artifacts/stair_ascent_transfer_resume_20261125'));import deploy_resume as d
REC=json.loads((Path(__file__).parent/'deployment_resume.json').read_text(encoding='utf-8-sig'));c=d.connect()
try:
 code=f'''from pathlib import Path
import json,hashlib,subprocess
base=Path({d.BASE!r});run=Path({REC['final_preserved_checkpoint']!r}).parent
ck=Path({REC['final_preserved_checkpoint']!r})
containers=[json.loads(x) for x in subprocess.check_output(['docker','ps','--format','{{{{json .}}}}']).decode().splitlines()]
active=[x['Names'] for x in containers if x['Names'].startswith('zxmulu-m20-python')]
assert not active,active
assert ck.is_file(),str(ck)
print(json.dumps(dict(checkpoint=str(ck),iteration=int(ck.stem.split('_')[-1]),sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),active_containers=active)))'''
 print(json.dumps(d.remote_json(c,code),indent=2))
finally:c.close()
