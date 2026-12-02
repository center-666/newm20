import json,sys,urllib.request,hashlib
from pathlib import Path
ROOT=Path(r'C:\Users\zhongxin\shixidoc\DeepRobotics_M20\M20_6D_V11_V13_20260921')
sys.path.insert(0,str(ROOT/'artifacts/stair_ascent_transfer_resume_20261125'))
import deploy_resume as d
rec=json.loads((ROOT/'artifacts/platform_support_resume_20261126/deployment.json').read_text())
c=d.connect()
try:
 job=rec['job']; run=rec['launch']['run_dir']; rel=rec['release']
 code=f'''
import json,re,subprocess,hashlib,urllib.request
from pathlib import Path
job=Path({job!r});run=Path({run!r});rel=Path({rel!r})
log=(job/'training.log').read_text(errors='replace')
hits=re.findall(r'Learning iteration\\s+(\\d+)/(\\d+)',log)
files=['source/rl_training/rl_training/v11_high_platform.py','source/rl_training/rl_training/v11_high_platform_core.py','source/rl_training/rl_training/v11_high_platform_cfg.py','source/rl_training/rl_training/v11_platform_training_env.py']
hashes={{p:hashlib.sha256((rel/p).read_bytes()).hexdigest() for p in files}}
containers=[json.loads(x) for x in subprocess.check_output(['docker','ps','--format','{{{{json .}}}}']).decode().splitlines()]
models=sorted(run.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[-1]))
tags={{}}
try: tags=json.loads(urllib.request.urlopen('http://127.0.0.1:6006/data/plugin/scalars/tags',timeout=5).read())
except Exception as e: tags={{'error':str(e)}}
run_tags=tags.get(run.name,{{}}) if isinstance(tags,dict) else {{}}
print(json.dumps(dict(iteration=hits[-1:] if hits else [],hashes=hashes,containers=[x['Names'] for x in containers],models=[p.name for p in models[-3:]],log_tail=log[-700:],tb_error=tags.get('error'),tb_control=[k for k in run_tags if k.startswith('HighPlatform/control/')],run_name=run.name)))
'''
 print(json.dumps(d.remote_json(c,code),indent=2))
finally:c.close()

