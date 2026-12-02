import json,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'artifacts/stair_ascent_transfer_resume_20261125'));import deploy_resume as d
rec=json.loads((ROOT/'artifacts/platform_support_resume_20261126/deployment_resume.json').read_text(encoding='utf-8-sig'));c=d.connect()
try:
 job=rec['job'];run=rec['launch']['run_dir'];name='zxmulu-m20-python-20261127-030207-498426'
 files=['source/rl_training/rl_training/v11_high_platform.py','source/rl_training/rl_training/v11_high_platform_core.py','source/rl_training/rl_training/v11_high_platform_cfg.py','source/rl_training/rl_training/v11_platform_training_env.py']
 code=f'''from pathlib import Path
import json,re,subprocess,hashlib
job=Path({job!r});run=Path({run!r});name={name!r};models=sorted(run.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[-1]));assert models
cs=[json.loads(x) for x in subprocess.check_output(['docker','ps','-a','--format','{{{{json .}}}}']).decode().splitlines()];row=[x for x in cs if x['Names']==name];assert row and row[0]['State']=='running',row
log=(job/'training.log').read_text(errors='replace');hits=re.findall(r'Learning iteration\\s+(\\d+)/(\\d+)',log)
print('LATEST_BEFORE_STOP',json.dumps(dict(iteration=hits[-1] if hits else None,checkpoint=models[-1].name,checkpoint_sha256=hashlib.sha256(models[-1].read_bytes()).hexdigest())))
subprocess.check_call(['docker','stop',name]);assert json.loads(subprocess.check_output(['docker','inspect',name]))[0]['State']['Status']=='exited'
for path in {files!r}:
 short=path.replace('/','__');src=job/'source_before'/short;dest=Path({rec['release']!r})/path;assert src.is_file();dest.write_bytes(src.read_bytes())
print(json.dumps(dict(stopped=name,restored={{p:hashlib.sha256((Path({rec['release']!r})/p).read_bytes()).hexdigest() for p in {files!r}}})))'''
 print(json.dumps(d.remote_json(c,code,timeout=300),indent=2))
finally:c.close()
