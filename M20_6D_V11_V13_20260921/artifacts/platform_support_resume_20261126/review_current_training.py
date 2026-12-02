import json,sys,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'artifacts/stair_ascent_transfer_resume_20261125'))
import deploy_resume as d
rec=json.loads((ROOT/'artifacts/platform_support_resume_20261126/deployment_current_resume.json').read_text())
c=d.connect()
try:
 code=f'''
from pathlib import Path
import json,re,subprocess,urllib.request,urllib.parse,concurrent.futures
job=Path({rec['job']!r});run=Path({rec['launch']['run_dir']!r});text=(job/'training.log').read_text(errors='replace')
hits=re.findall(r'Learning iteration\\s+(\\d+)/(\\d+)',text)
models=sorted(run.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[-1]))
containers=[json.loads(x) for x in subprocess.check_output(['docker','ps','--format','{{{{json .}}}}']).decode().splitlines()]
base='http://127.0.0.1:6006/data/plugin/scalars/'
alltags=json.load(urllib.request.urlopen(base+'tags',timeout=20))
runs=[{rec['name']!r},'platform_support_heading_resume89800_to99800_20261127','stair_rear_reach15_resume_to85999_20261126']
selected=[]
for r in runs:
 for t in alltags.get(r,{{}}):
  platform=t.startswith('TerrainEpisodes/single_high_platform/')
  level=any('/'+x+'/' in t for x in ('all_levels','level_05','level_07','level_09','level_10'))
  measure=any(x in t for x in ('platform_success','four_wheel','first_front','stable_recovery','wall_contact','wall_impact','clean','post_top','low_body','support_height','roll','relapse','completed','window_episodes'))
  if (platform and level and measure) or t.startswith(('HighPlatform/control/','HighPlatform/style/rear_ground','HighPlatform/style/front_transfer_pitch','HighPlatform/style/deck_direction','Loss/')) or t in ('Train/mean_reward','Train/mean_episode_length'):
   selected.append((r,t))
def read(pair):
 r,t=pair
 try:
  v=json.load(urllib.request.urlopen(base+'scalars?'+urllib.parse.urlencode(dict(run=r,tag=t)),timeout=20))
  if not v:return r,t,{{}}
  tail=v[-20:];return r,t,dict(last=v[-1],recent_mean=sum(x[2] for x in tail)/len(tail),n=len(v),early=v[:3])
 except Exception as e:return r,t,dict(error=str(e))
metrics={{r:{{}} for r in runs}}
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
 for r,t,v in pool.map(read,selected):metrics[r][t]=v
print(json.dumps(dict(iteration=hits[-1:] if hits else [],checkpoint=str(models[-1]) if models else None,containers=[x['Names'] for x in containers],traceback='Traceback (most recent call last)' in text,tail=text[-900:],metrics=metrics)))
'''
 result=d.remote_json(c,code,timeout=500)
 out=ROOT/'artifacts/platform_support_resume_20261126/training_review_20261128.json';out.write_text(json.dumps(result,indent=2),encoding='utf8')
 print(json.dumps({k:v for k,v in result.items() if k!='metrics'},indent=2))
 for run,metrics in result['metrics'].items():
  print('RUN',run)
  for tag,v in metrics.items():
   if ('/all_levels/' in tag or tag.startswith(('HighPlatform/control/','HighPlatform/style/rear_ground','HighPlatform/style/front_transfer_pitch','HighPlatform/style/deck_direction','Loss/'))):print(tag, json.dumps({k:v.get(k) for k in ('last','recent_mean','n')}))
 print('SAVED',out)
finally:c.close()


