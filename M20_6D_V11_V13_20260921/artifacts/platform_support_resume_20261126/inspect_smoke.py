import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'artifacts/stair_ascent_transfer_resume_20261125'));import deploy_resume as d
name='platform_pitch_reach15_resume93200_plus10000_20261127';job=d.BASE+'/onepolicy_jobs/'+name;c=d.connect()
try:
 code=f'''from pathlib import Path
import json,subprocess
j=Path({job!r});log=j/'smoke.log';print(json.dumps(dict(files=[x.name for x in j.iterdir()],tail=log.read_text(errors='replace')[-1500:] if log.exists() else '',containers=[json.loads(x)['Names'] for x in subprocess.check_output(['docker','ps','--format','{{{{json .}}}}']).decode().splitlines()])))'''
 print(d.remote_json(c,code))
finally:c.close()
