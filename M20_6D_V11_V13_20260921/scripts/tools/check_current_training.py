"""Read-only training and TensorBoard audit with interactive SSH authentication."""
from pathlib import Path
import json,getpass,datetime
import paramiko
import deploy_stair_repaired_resume as d

record=json.loads((d.ROOT/'latest_platform_training.json').read_text(encoding='utf8'))
c=paramiko.SSHClient();c.load_system_host_keys()
c.connect('10.12.92.139',port=2222,username='root',key_filename=str(d.ROOT.parent.parent/'zhongxin'),
    passphrase=getpass.getpass('SSH key passphrase: '),look_for_keys=False,allow_agent=False,timeout=20)
try:
    result=d.remote(c,fr'''
from pathlib import Path
import json,subprocess,re,datetime,urllib.request,urllib.parse
job=Path({record['job']!r});run=Path({record['run_dir']!r});log=(job/'training.log').read_text(errors='replace')
info=json.loads(subprocess.check_output(['docker','inspect',{record['container']!r}]))[0]
checkpoints=[p for p in run.glob('model_*.pt') if p.stem.split('_')[-1].isdigit()]
r=dict(run_name={record['run_name']!r},checked_beijing=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
 running=info['State']['Running'],exit_code=info['State']['ExitCode'],traceback='Traceback (most recent call last)' in log,
 iteration=re.findall(r'Learning iteration\s+(\d+/\d+)',log)[-1],
 latest_checkpoint=max(checkpoints,key=lambda p:int(p.stem.split('_')[-1])).name if checkpoints else None,metrics={{}})
for name,pattern in [('elapsed',r'Time elapsed:\s*([^\n]+)'),('eta',r'ETA:\s*([^\n]+)'),('iteration_time',r'Iteration time:\s*([^\n]+)')]:
 a=re.findall(pattern,log);r[name]=a[-1] if a else None
try:
 base='http://127.0.0.1:6006/data/plugin/scalars/'
 tags=json.load(urllib.request.urlopen(base+'tags',timeout=10)).get({record['run_name']!r},{{}})
 for tag in tags:
  if tag.startswith('B1Course/') or ('/all_levels/' in tag and ('/quality/' in tag or any(s in tag for s in ['mean_episode_seconds','mean_abs_vx_error','window_episodes','platform_success_rate']))) or tag.startswith(('Episode_Termination/','Loss/')) or tag in ['Train/mean_reward','Train/mean_episode_length','Episode_Reward/first_swing_height','Episode_Reward/first_swing_landing']:
   values=json.load(urllib.request.urlopen(base+'scalars?'+urllib.parse.urlencode(dict(run={record['run_name']!r},tag=tag)),timeout=10))
   if values:r['metrics'][tag]=dict(last=values[-5:],early=[v for v in values if 33300<=v[1]<=33500][-3:])
 r['tensorboard_ok']=True
except Exception as e:r['tensorboard_error']=str(e)
print(json.dumps(r))
''')
    out=d.ROOT/'artifacts/b1_entry_50_40_30_resume_20261122'
    path=out/('status_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'.json')
    path.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='metrics'},indent=2))
    for key,data in result['metrics'].items():
        print(key, data['last'][-1][1:])
    print('SAVED',path)
finally:c.close()
