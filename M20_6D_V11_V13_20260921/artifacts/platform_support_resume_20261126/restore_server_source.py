import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];ART=Path(__file__).parent;sys.path.insert(0,str(ROOT/'artifacts/stair_ascent_transfer_resume_20261125'));import deploy_resume as d
rec=json.loads((ART/'deployment_resume.json').read_text(encoding='utf-8-sig'));c=d.connect();paths=['source/rl_training/rl_training/v11_high_platform.py','source/rl_training/rl_training/v11_high_platform_core.py','source/rl_training/rl_training/v11_high_platform_cfg.py','source/rl_training/rl_training/v11_platform_training_env.py']
try:
 expected={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths};s=c.open_sftp()
 try:
  for p in paths:
   remote=rec['release']+'/'+p;tmp=remote+'.revert_tmp';data=(ROOT/p).read_bytes();f=s.open(tmp,'wb');f.write(data);f.close();s.posix_rename(tmp,remote)
  actual={p:hashlib.sha256(s.open(rec['release']+'/'+p,'rb').read()).hexdigest() for p in paths}
  assert actual==expected,(expected,actual)
 finally:s.close()
 status_code=f'''import json,subprocess
name='zxmulu-m20-python-20261127-030207-498426';state=json.loads(subprocess.check_output(['docker','inspect',name]))[0]['State'];print(json.dumps(dict(status=state['Status'],exit_code=state['ExitCode'])))'''
 status=d.remote_json(c,status_code)
 print(json.dumps(dict(remote_status=status,restored_hashes=actual),indent=2))
finally:c.close()
