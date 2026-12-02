import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'artifacts/stair_ascent_transfer_resume_20261125'));import deploy_resume as d
c=d.connect()
try:
 code='''import json,subprocess
for name in ['zxmulu-m20-python-20261127-030207-498426']:
 try: print(json.dumps(json.loads(subprocess.check_output(['docker','inspect',name]))[0]['State']))
 except Exception as e: print(str(e))'''
 print(d.remote_json(c,code,timeout=120))
finally:c.close()
