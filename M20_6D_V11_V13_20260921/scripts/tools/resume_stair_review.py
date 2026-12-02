"""Scoped deployment of the reviewed stair fixes; explicit operations only."""
from pathlib import Path
import argparse,datetime,hashlib,json,shlex
import resume_platform_credit as d

ROOT=d.ROOT;JOB=d.JOB;RELEASE=d.RELEASE;BASE=d.BASE
RECORD=ROOT/'platform_stair_resume.json'
SOURCE_RUN='2026-11-17_11-51-15_v11_platform_fresh_20261117_194852'
FILES=[
 'source/rl_training/rl_training/'+name for name in (
 'v11_high_platform_core.py','v11_high_platform.py','v11_high_platform_cfg.py',
 'v11_platform_transition.py','v11_platform_training_env.py','v11_stair_episode_metrics.py',
 'v11_edge_geometry.py','v11_stair_entry.py','v11_terrain_tracker.py',
 'tasks/manager_based/locomotion/velocity/mdp/v11_continuous.py',
 'tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/v11_platform_foundation_env_cfg.py',
 'tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/v11_continuous_env_cfg.py')]
FILES += ['scripts/tools/'+name for name in ('smoke_v11_platform_foundation.py',
 'test_v11_single_high_platform.py','test_v11_platform_transition.py')]

def save(record):
    RECORD.write_text(json.dumps(record,indent=2),encoding='utf8')

def stage(c):
    if RECORD.exists():raise RuntimeError('Deployment record exists; inspect before creating another run')
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    record=dict(job=JOB,release=RELEASE,patch=JOB+'/stair_review_'+stamp,
        source_run=JOB+'/logs/rsl_rl/M20-V11-Platform-Foundation/'+SOURCE_RUN,
        run_name='v11_stair_review_resume4000_'+stamp,resume_iteration=4000,
        target_iteration=30000,remaining_iterations=26000,num_envs=8192,save_interval=200,files=[])
    checkpoint=record['source_run']+'/model_4000.pt';record['checkpoint']=checkpoint
    d.remote_python(c,f'''
from pathlib import Path
import subprocess,json,hashlib
base=Path('/mnt/afs2/zxmulu').resolve();job=Path({JOB!r}).resolve();release=Path({RELEASE!r}).resolve()
run=Path({record['source_run']!r}).resolve();cp=run/'model_4000.pt'
assert base in release.parents and job in run.parents and cp.is_file() and not cp.is_symlink()
assert cp.stat().st_size>1000000
for cid in subprocess.check_output(['docker','ps','-q'],text=True).split():
 a=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
 assert str(job) not in ' '.join(a['Config'].get('Cmd',[])),('Training is still active',a['Name'])
print('RESUME_CHECKPOINT_VERIFIED',cp,hashlib.sha256(cp.read_bytes()).hexdigest())
''')
    s=c.open_sftp()
    try:
        s.mkdir(record['patch']);s.mkdir(record['patch']+'/source_before')
        for relative in FILES:
            local=ROOT/relative;data=local.read_bytes();target=RELEASE+'/'+relative
            try:
                with s.open(target,'rb') as f:before=f.read()
            except FileNotFoundError:before=None
            if before==data:continue
            if before is not None:
                with s.open(record['patch']+'/source_before/'+relative.replace('/','__'),'wb') as f:f.write(before)
            temp=target+'.stair_review_upload'
            with s.open(temp,'wb') as f:f.write(data)
            s.posix_rename(temp,target)
            with s.open(target,'rb') as f:actual=f.read()
            assert actual==data,relative
            record['files'].append(dict(path=relative,before_sha256=hashlib.sha256(before).hexdigest() if before else None,
                after_sha256=hashlib.sha256(data).hexdigest()))
        with s.open(record['patch']+'/source_manifest.json','w') as f:f.write(json.dumps(record,indent=2))
    finally:s.close()
    save(record);print('SYNCED',json.dumps(record),flush=True)

def validate(c):
    record=json.loads(RECORD.read_text());patchdir=record['patch']
    wrapper=f'''import sys,runpy,py_compile,json
from pathlib import Path
release=Path({RELEASE!r});patch=Path({patchdir!r})
for relative in {FILES!r}:py_compile.compile(str(release/relative),doraise=True,cfile=str(patch/(relative.replace('/','__')+'.pyc')))
sys.path.insert(0,str(release/'source/rl_training'))
script=release/'scripts/tools/smoke_v11_platform_foundation.py'
sys.argv=[str(script),'--headless','--device','cuda:0','--output',str(patch/'smoke.json')]
runpy.run_path(str(script),run_name='__main__')
'''
    s=c.open_sftp()
    try:
        with s.open(patchdir+'/validate.py','w') as f:f.write(wrapper)
    finally:s.close()
    d.remote_python(c,f'''
from pathlib import Path
import subprocess,json
patch=Path({patchdir!r})
with (patch/'validation.log').open('ab') as log:
 p=subprocess.Popen(['bash',{BASE+'/run_m20_docker_v3.sh'!r},'python',str(patch/'validate.py')],
  stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print('VALIDATION_STARTED',p.pid)
''')

def repair(c):
    record=json.loads(RECORD.read_text());s=c.open_sftp();changed=[]
    try:
        for relative in FILES:
            data=(ROOT/relative).read_bytes();target=RELEASE+'/'+relative
            with s.open(target,'rb') as f:before=f.read()
            if data==before:continue
            digest=hashlib.sha256(before).hexdigest()
            with s.open(record['patch']+'/source_before/repair_'+digest[:10]+'_'+Path(relative).name,'wb') as f:f.write(before)
            with s.open(target+'.stair_review_upload','wb') as f:f.write(data)
            s.posix_rename(target+'.stair_review_upload',target)
            with s.open(target,'rb') as f:assert f.read()==data
            changed.append(dict(path=relative,before_sha256=digest,after_sha256=hashlib.sha256(data).hexdigest()))
        record.setdefault('repairs',[]).extend(changed);save(record)
        with s.open(record['patch']+'/source_manifest.json','w') as f:f.write(json.dumps(record,indent=2))
    finally:s.close()
    print('REPAIRED',json.dumps(changed),flush=True)

def status(c):
    record=json.loads(RECORD.read_text());patchdir=record['patch']
    d.remote_python(c,f'''
from pathlib import Path
import json,subprocess,re
patch=Path({patchdir!r});root=Path({JOB!r})/'logs/rsl_rl/M20-V11-Platform-Foundation'
for name in ('validation.log','training.log'):
 p=patch/name
 if name=='validation.log' and (patch/'smoke.json').exists():continue
 if p.is_file():print('LOG',name,p.read_text(errors='replace').rsplit('Container:',1)[-1][-3500:])
if (patch/'smoke.json').exists():
 a=json.loads((patch/'smoke.json').read_text());print('SMOKE',json.dumps({{k:a.get(k) for k in ('status','actor_dim','critic_dim','ppo_updates','checkpoint_reload')}}))
for run in root.glob('*'+{record['run_name']!r}):
 print('NEW_RUN',run)
 print('CHECKPOINTS',[(p.name,p.stat().st_size) for p in run.glob('model_*.pt')])
 print('EVENTS',[(p.name,p.stat().st_size) for p in run.glob('events.out.tfevents.*')])
for cid in subprocess.check_output(['docker','ps','-aq'],text=True).split():
 a=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
 if str(patch) in ' '.join(a['Config'].get('Cmd',[])):print('CONTAINER',a['Name'],a['Id'][:12],a['State']['Status'],a['State']['ExitCode'])
''',timeout=120)

def launch(c):
    record=json.loads(RECORD.read_text());patchdir=record['patch']
    d.remote_python(c,f'''
from pathlib import Path
import json,subprocess
patch=Path({patchdir!r});smoke=json.loads((patch/'smoke.json').read_text())
assert smoke['status']=='PASS' and smoke['ppo_updates']==1 and smoke['checkpoint_reload']
for cid in subprocess.check_output(['docker','ps','-q'],text=True).split():
 a=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
 assert {JOB!r} not in ' '.join(a['Config'].get('Cmd',[])),('Job still active',a['Name'])
assert not list((Path({JOB!r})/'logs/rsl_rl/M20-V11-Platform-Foundation').glob('*'+{record['run_name']!r}))
''')
    wrapper=f'''import os,sys,runpy,json
from pathlib import Path
job=Path({JOB!r});release=Path({RELEASE!r});os.chdir(job)
source=str(release/'source/rl_training');sys.path.insert(0,source)
os.environ['PYTHONPATH']=source+os.pathsep+os.environ.get('PYTHONPATH','');os.environ['PYTHONUNBUFFERED']='1'
script=release/'scripts/reinforcement_learning/rsl_rl/train.py';sys.path.insert(0,str(script.parent))
sys.argv=[str(script),'--task','M20-HighPlatform-V11-Foundation-v0','--headless','--device','cuda:0',
 '--seed','42','--num_envs','8192','--max_iterations','26000','--resume','--load_run',{SOURCE_RUN!r},
 '--checkpoint','model_4000.pt','--run_name',{record['run_name']!r}]
print('REVIEWED_RESUME_ARGS='+json.dumps(sys.argv),flush=True)
runpy.run_path(str(script),run_name='__main__')
'''
    s=c.open_sftp()
    try:
        with s.open(patchdir+'/launch.py','w') as f:f.write(wrapper)
    finally:s.close()
    d.remote_python(c,f'''
from pathlib import Path
import subprocess,json,time
patch=Path({patchdir!r})
with (patch/'training.log').open('xb') as log:
 p=subprocess.Popen(['bash',{BASE+'/run_m20_docker_v3.sh'!r},'python',str(patch/'launch.py')],
   stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print('RESUME_STARTED',p.pid)
''')
    record['launch_requested']=True;save(record)

def finalize(c):
    record=json.loads(RECORD.read_text());patchdir=record['patch']
    # Verify actual training and exact source before deleting any checkpoint.
    code=f'''
from pathlib import Path
import subprocess,json,re,hashlib
job=Path({JOB!r}).resolve();patch=Path({patchdir!r}).resolve();old=Path({record['source_run']!r}).resolve()
root=job/'logs/rsl_rl/M20-V11-Platform-Foundation';runs=list(root.glob('*'+{record['run_name']!r}));assert len(runs)==1,runs
new=runs[0].resolve();assert job in old.parents and job in new.parents and new!=old
log=(patch/'training.log').read_text(errors='replace')
assert 'Loading model checkpoint from:' in log and {record['checkpoint']!r} in log
iterations=[int(x) for x in re.findall(r'Learning iteration\\s+(\\d+)/',log)];assert iterations and max(iterations)>4000,iterations[-5:]
assert 'Traceback (most recent call last)' not in log
running=[]
for cid in subprocess.check_output(['docker','ps','-q'],text=True).split():
 a=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
 if str(patch/'launch.py') in ' '.join(a['Config'].get('Cmd',[])):running.append(a['Name'])
assert len(running)==1,running
agent=(new/'params/agent.yaml').read_text();env=(new/'params/env.yaml').read_text()
assert 'save_interval: 200' in agent and 'resume: true' in agent
assert 'strict_stair_step_order: true' in env and 'num_envs: 8192' in env
assert 'min_clearance_m: 0.52' in env and 'exit_joint_slack_rad: 0.15' in env
events=list(new.glob('events.out.tfevents.*'));assert events and sum(p.stat().st_size for p in events)>100
view=job/'tensorboard_view';view.mkdir(exist_ok=True)
link=view/{record['run_name']!r}
if link.is_symlink():assert link.resolve()==new
elif link.exists():raise RuntimeError('Unexpected existing TensorBoard path')
else:link.symlink_to(new,target_is_directory=True)
assert old.name=={SOURCE_RUN!r} and not (root/{SOURCE_RUN!r}).is_symlink()
assert (old/'model_4000.pt').is_file()
removed=[];kept=[]
for p in sorted(old.iterdir()):
 m=re.fullmatch(r'model_(\\d+)\\.pt',p.name)
 if not m:continue
 assert p.is_file() and not p.is_symlink() and p.resolve().parent==old,p
 iteration=int(m.group(1))
 if iteration%2000:removed.append(dict(path=str(p),iteration=iteration,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 else:kept.append(p.name)
manifest=dict(source_run=str(old),new_run=str(new),container=running[0],latest_verified_iteration=max(iterations),
 tensorboard_link=str(link),remove=removed,keep=kept,delete_bytes=sum(x['bytes'] for x in removed))
(patch/'checkpoint_prune_manifest.json').write_text(json.dumps(manifest,indent=2))
for item in removed:Path(item['path']).unlink()
assert (old/'model_4000.pt').is_file()
assert all(int(p.stem[6:])%2000==0 for p in old.glob('model_*.pt') if p.stem[6:].isdigit())
assert list(old.glob('events.out.tfevents.*')) and (old/'params/agent.yaml').is_file()
print('FINALIZED',json.dumps({{k:v for k,v in manifest.items() if k!='remove'}}),'removed_count',len(removed))
'''
    output=d.remote_python(c,code,timeout=180)
    record['finalization_output']=output
    line=next(x for x in output.splitlines() if x.startswith('FINALIZED '))
    details,_=json.JSONDecoder().raw_decode(line[len('FINALIZED '):])
    record.update(details);record['state']='TRAINING_VERIFIED';record['resume']=True
    save(record)
    latest=ROOT/'latest_platform_training.json'
    backup=ROOT/'artifacts'/record['run_name'];backup.mkdir(parents=True,exist_ok=True)
    if latest.exists() and not (backup/'previous_latest_platform_training.json').exists():
        (backup/'previous_latest_platform_training.json').write_bytes(latest.read_bytes())
    latest.write_text(json.dumps(record,indent=2),encoding='utf8')

def tensorboard(c):
    from torch.utils.tensorboard import SummaryWriter
    record=json.loads(RECORD.read_text());name=record['run_name']
    layout={
      'Stair review - training':{
        'Mean reward':['Multiline',['^Train/mean_reward$']],
        'Episode length':['Multiline',['^Train/mean_episode_length$']],
        'Collection and update seconds':['Multiline',['^Perf/(collection_time|learning_time)$']],
        'Value loss':['Multiline',['^Loss/value$']]},
      'Stair review - ascent':{
        'Loaded skipped tread fraction':['Multiline',['^Transition/ascent/skipped_tread_loaded_fraction$']],
        'Target active and scan missing counts':['Multiline',['^Transition/ascent/(target_active_envs|target_scan_missing_envs)$']],
        'Front lift after top support cost':['Multiline',['^Transition/ascent/top_front_unnecessary_lift_cost$']],
        'Top-confirmed episode rate by terrain level':['Multiline',['^TerrainEpisodes/pyramid_stairs_inv/level_[0-9]+/v11_top_confirmed_rate$']]},
      'Stair review - descent':{
        'Root height above loaded support plane m':['Multiline',['^Transition/descent/body_clearance_m$']],
        'Low-clearance fraction':['Multiline',['^Transition/descent/body_low_clearance_fraction$']],
        'Loaded rear thigh body angles deg':['Multiline',['^Transition/rear_thigh/(hl|hr)_angle_deg$']],
        'Loaded rear knee angles deg':['Multiline',['^Transition/rear_knee/(hl|hr)_angle_deg$']],
        'At least one completed descent step - not whole flight':['Multiline',['^TerrainEpisodes/pyramid_stairs/level_[0-9]+/at_least_one_completed_descent_step_rate$']]},
      'Stair review - flat recovery':{
        'Recovery joint pose cost':['Multiline',['^Transition/(ascent|descent)/joint_pose_cost$']],
        'Recovery clearance m':['Multiline',['^Transition/(ascent|descent)/clearance_m$']],
        'Episode recovery bad-pose fraction':['Multiline',['^TerrainEpisodes/pyramid_stairs(_inv)?/all_levels/diagnosis/restore_bad_joint_pose_fraction$']]},
      'High platform - distance curriculum':{
        'Mean level':['Multiline',['^HighPlatform/curriculum/level_index_mean$']],
        'Forward net distance and promotion threshold m':['Multiline',['^HighPlatform/curriculum/(forward_net_distance_m|promotion_distance_m)$']],
        'Route episode success by level':['Multiline',['^TerrainEpisodes/single_high_platform/level_[0-9]+/platform_success_rate$']],
        'Physical support rejected by old sweep gate counts':['Multiline',['^HighPlatform/[0-9]+cm/support_audit/(front|rear)_legacy_rejected_wheels$']]}}
    local=ROOT/'artifacts'/name/'dashboard';local.mkdir(parents=True,exist_ok=True)
    writer=SummaryWriter(str(local));writer.add_custom_scalars(layout);writer.close()
    d.remote_python(c,f'''
from pathlib import Path
import json
job=Path({JOB!r});runs=list((job/'logs/rsl_rl/M20-V11-Platform-Foundation').glob('*'+{name!r}));assert len(runs)==1
view=job/'tensorboard_view';link=view/{name!r}
if link.is_symlink():assert link.resolve()==runs[0].resolve()
elif link.exists():raise RuntimeError('Unexpected existing TensorBoard path')
else:link.symlink_to(runs[0],target_is_directory=True)
(view/'Dashboard_stair_review').mkdir(exist_ok=True)
print('TB_RUN_LINK',link)
''')
    s=c.open_sftp()
    try:
        for event in local.glob('events.out.tfevents.*'):
            s.put(str(event),JOB+'/tensorboard_view/Dashboard_stair_review/'+event.name)
        with s.open(record['patch']+'/tensorboard_layout.json','w') as f:f.write(json.dumps(layout,indent=2))
    finally:s.close()
    record['tensorboard']='http://127.0.0.1:16006/#custom_scalars';save(record)
    print('TENSORBOARD_LAYOUT_READY',record['tensorboard'],flush=True)

def inspect(c):
    d.remote_python(c,f'''
from pathlib import Path
import json,subprocess,hashlib,os
job=Path({JOB!r});release=Path({RELEASE!r});root=job/'logs/rsl_rl/M20-V11-Platform-Foundation'
print('DISK',subprocess.check_output(['df','-h',str(job)],text=True))
for run in sorted(root.iterdir()):
 if not run.is_dir():continue
 pts=sorted((p for p in run.glob('model_*.pt') if p.stem[6:].isdigit()),key=lambda p:int(p.stem[6:]))
 print('RUN',run.name,'MODELS',len(pts),'RANGE',[p.name for p in pts[:2]+pts[-2:]],'4000',(run/'model_4000.pt').is_file())
 if '20261117_194852' in run.name:
  cp=run/'model_4000.pt';print('RESUME_SOURCE',str(run),'CP_BYTES',cp.stat().st_size if cp.exists() else None)
  print('OLD_AGENT',(run/'params/agent.yaml').read_text()[:2300])
for cid in subprocess.check_output(['docker','ps','-q'],text=True).split():
 a=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
 print('CONTAINER',a['Id'][:12],a['Name'],a['State']['Status'],a['Config']['Cmd'])
 if str(job) in ' '.join(a['Config'].get('Cmd',[])):
  log=subprocess.run(['docker','logs','--tail','40',cid],capture_output=True,text=True)
  print('TAIL',(log.stdout+log.stderr)[-4000:])
print('HELPER',(Path({BASE!r})/'run_m20_docker_v3.sh').read_text())
print('TB',subprocess.run(['pgrep','-af','tensorboard'],capture_output=True,text=True).stdout)
view=job/'tensorboard_view'
if view.is_dir():print('TB_LINKS',[(p.name,str(p.resolve())) for p in view.iterdir()])
print('SOURCE_HASHES',json.dumps({{str(p.relative_to(release)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (release/'source/rl_training').rglob('*.py')}}))
''',timeout=120)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['inspect','stage','validate','status','launch','finalize','console']);args=parser.parse_args()
    c=d.connect()
    c.get_transport().set_keepalive(30)
    try:
        if args.operation=='console':
            import importlib.util,traceback
            while True:
                operation=input('operation > ').strip()
                if operation=='quit':break
                if operation not in ('validate','status','launch','finalize','repair','tensorboard'):print('Unknown operation');continue
                spec=importlib.util.spec_from_file_location('current_deployer',__file__)
                current=importlib.util.module_from_spec(spec);spec.loader.exec_module(current)
                try:getattr(current,operation)(c)
                except Exception:traceback.print_exc()
        else:globals()[args.operation](c)
    finally:c.close()

if __name__=='__main__':main()
