import getpass,json,re,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'artifacts/stair_ascent_transfer_resume_20261125'))
import deploy_resume as d
rec=json.loads((Path(__file__).parent/'deployment.json').read_text(encoding='utf-8-sig'));client=d.connect();job=rec['job'];run=rec['launch']['run_dir'];name=rec['name'];target=rec['target']
try:
 while True:
  code=f'''import json,re,subprocess
from pathlib import Path
job=Path({job!r});run=Path({run!r});name={name!r};target={target}
log=(job/'training.log').read_text(errors='replace');hits=re.findall(r'Learning iteration\\s+(\\d+)/(\\d+)',log);models=sorted(run.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[-1]))
containers=[json.loads(x) for x in subprocess.check_output(['docker','ps','--format','{{{{json .}}}}']).decode().splitlines()]
active=any(name in x.get('Names','') for x in containers)
print(json.dumps(dict(step=int(hits[-1][0]) if hits else None,total=int(hits[-1][1]) if hits else None,active=active,models=[p.name for p in models[-2:]],tail=log[-350:])))'''
  state=d.remote_json(client,code);print(json.dumps(state),flush=True)
  if state['step'] is not None and state['step']>=target-1 and not state['active']:break
  if state['step'] is not None and state['step']>=target-1 and state['models'] and int(state['models'][-1].split('_')[1].split('.')[0])>=target:break
  time.sleep(60)
finally:client.close()

