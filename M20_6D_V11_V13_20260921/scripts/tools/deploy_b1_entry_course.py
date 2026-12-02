"""Resume the approved 50/40/30 B1 curriculum; remove only its named predecessor.

Credentials are requested interactively, never stored. Removal is a separate
stage gated by successful PPO smoke, real new updates and a saved checkpoint.
"""
import argparse
import contextlib
import io
import json
import getpass
from pathlib import Path
import paramiko
import deploy_stair_repaired_resume as d

ART=d.ROOT/'artifacts/b1_entry_50_40_30_resume_20261122'
RECORD=ART/'deployment_record.json'
PREVIOUS=d.BASE+'/onepolicy_jobs/stair_B1_surface_credit_resume25000_20261121_223123'


def save(record):RECORD.write_text(json.dumps(record,indent=2),encoding='utf8')


def stage(c):
    assert not RECORD.exists(),'Deployment exists; inspect status instead of starting twice'
    previous=json.loads((d.ROOT/'latest_platform_training.json').read_text())
    assert previous['job']==PREVIOUS
    source=d.remote(c,f'''
from pathlib import Path
import json,subprocess,hashlib,time
job=Path({PREVIOUS!r}).resolve();run=Path({previous['run_dir']!r}).resolve()
assert job.parent==Path({d.BASE+'/onepolicy_jobs'!r}).resolve() and job in run.parents
assert list(run.glob('model_*.pt'))
stopped=[]
for cid in subprocess.check_output(['docker','ps','-q'],text=True).split():
 info=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
 if str(job/'launch.py') in ' '.join(info['Config'].get('Cmd',[])):
  subprocess.run(['docker','stop','--time','30',cid],check=True,stdout=subprocess.PIPE)
  assert not json.loads(subprocess.check_output(['docker','inspect',cid]))[0]['State']['Running']
  stopped.append(info['Name'].lstrip('/'))
cp=max(run.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[-1]));a=cp.stat();time.sleep(.5)
assert a.st_size==cp.stat().st_size and a.st_mtime_ns==cp.stat().st_mtime_ns and a.st_size>1000000
print(json.dumps(dict(source_job=str(job),source_run=str(run),checkpoint=str(cp),iteration=int(cp.stem.split('_')[-1]),bytes=a.st_size,sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),stopped=stopped)))
''')
    assert source['iteration']<40000,'Source already at target: inspect before starting'
    (ART/'source_inspection.json').write_text(json.dumps(source,indent=2))
    (ART/'previous_training.json').write_text(json.dumps(previous,indent=2))
    with contextlib.redirect_stdout(io.StringIO()):
        d.stage(c,run_prefix=f'b1_entry_50_40_30_resume{source["iteration"]}_',target_iteration=40000)
    record=json.loads(RECORD.read_text())
    cp=d.remote(c,f'''
from pathlib import Path
import json,hashlib,shutil
job=Path({record['job']!r});p=job/'logs/rsl_rl/M20-V11-Platform-Foundation/resume_source/model_{source['iteration']}.pt'
p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists()
shutil.copy2({source['checkpoint']!r},p)
assert not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()=={source['sha256']!r}
print(json.dumps(dict(independent_resume_checkpoint=str(p))))
''')
    record.update(cp);record['delete_predecessor']=PREVIOUS;save(record)
    print(json.dumps({k:record[k] for k in ['run_name','state','resume_iteration','target_iteration','remaining_iterations','independent_resume_checkpoint']},indent=2))


def status(c):
    record=json.loads(RECORD.read_text())
    result=d.remote(c,f'''
from pathlib import Path
import json,re,subprocess
job=Path({record['job']!r});smoke=job/'smoke.json'
s=(job/'smoke.log').read_text(errors='replace') if (job/'smoke.log').exists() else ''
t=(job/'training.log').read_text(errors='replace') if (job/'training.log').exists() else ''
print(json.dumps(dict(smoke=json.loads(smoke.read_text()).get('status') if smoke.exists() else None,
 smoke_error='Traceback (most recent call last)' in s,smoke_tail=s[-2500:],training_tail=t[-1000:],iterations=re.findall(r'Learning iteration\\s+(\\d+/\\d+)',t)[-2:],training_error='Traceback (most recent call last)' in t,containers=subprocess.check_output(['docker','ps','--format','{{{{.Names}}}} {{{{.Status}}}}'],text=True))))
''')
    (ART/'latest_status.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


def launch(c):
    record=json.loads(RECORD.read_text())
    with contextlib.redirect_stdout(io.StringIO()):d.launch(c,record)
    print('Isaac smoke PASS; resume launched')


def finalize(c):
    record=json.loads(RECORD.read_text())
    result=d.remote(c,f'''
from pathlib import Path
import json,re,hashlib,subprocess,shutil,datetime
job=Path({record['job']!r}).resolve();base=Path({d.BASE+'/onepolicy_jobs'!r}).resolve()
old=Path({PREVIOUS!r});assert job.parent==base and old.parent.resolve()==base and not old.is_symlink() and old!=job
run=next((job/'logs/rsl_rl/M20-V11-Platform-Foundation').glob('*'+{record['run_name']!r}))
log=(job/'training.log').read_text(errors='replace');it=re.findall(r'Learning iteration\\s+(\\d+)/{record['target_iteration']}',log)
assert it and int(it[-1])>{record['resume_iteration']},log[-2000:]
assert 'Traceback (most recent call last)' not in log
cfg=(run/'params/env.yaml').read_text();agent=(run/'params/agent.yaml').read_text()
assert 'b1_entry_50cm:' in cfg and 'b1_entry_40cm:' in cfg and 'b1_entry_30cm:' in cfg and 'b1_entry_60cm:' not in cfg
assert 'resume: true' in agent and 'max_iterations: {record['remaining_iterations']}' in agent
for item in {record['source_manifest']!r}:
 assert hashlib.sha256((Path({d.RELEASE!r})/item['path']).read_bytes()).hexdigest()==item['sha256']
cp=Path({record['independent_resume_checkpoint']!r})
assert job in cp.resolve().parents and not cp.is_symlink() and old.resolve() not in cp.resolve().parents
assert hashlib.sha256(cp.read_bytes()).hexdigest()=={record['source']['sha256']!r}
saved=list(run.glob('model_*.pt'));assert saved and all(p.stat().st_size>1000000 for p in saved)
containers=[]
for cid in subprocess.check_output(['docker','ps','-q'],text=True).split():
 info=json.loads(subprocess.check_output(['docker','inspect',cid]))[0];cmd=' '.join(info['Config'].get('Cmd',[]))
 assert str(old/'launch.py') not in cmd
 if str(job/'launch.py') in cmd:containers.append(info['Name'].lstrip('/'))
assert len(containers)==1
view=Path({d.VIEW!r});alias=view/{record['run_name']!r}
if not alias.exists():alias.symlink_to(run,target_is_directory=True)
removed_aliases=[]
for p in list(view.iterdir()):
 if p.is_symlink() and (p.resolve()==old.resolve() or old.resolve() in p.resolve().parents):
  p.unlink();removed_aliases.append(str(p))
p=view/old.name
if p.exists():
 assert p.is_dir() and p.parent==view and not p.is_symlink();shutil.rmtree(p);removed_aliases.append(str(p))
models=len(list(old.rglob('model_*.pt'))) if old.exists() else 0
events=len(list(old.rglob('events.out.tfevents.*'))) if old.exists() else 0
if old.exists():shutil.rmtree(old)
assert not old.exists() and cp.is_file()
print(json.dumps(dict(state='RUNNING',run_dir=str(run),container=containers[0],last_logged_iteration=int(it[-1]),tensorboard_alias=str(alias),deleted_directory=str(old),removed_model_paths=models,removed_event_files=events,removed_aliases=removed_aliases,source_independently_preserved=True,checkpoints=[p.name for p in saved],checked_beijing=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat())))
''')
    record.update(result);record['tensorboard']=dict(url='http://127.0.0.1:16006/#scalars',run_name=record['run_name'],alias=result['tensorboard_alias'])
    save(record);(d.ROOT/'latest_platform_training.json').write_text(json.dumps(record,indent=2),encoding='utf8')
    (ART/'cleanup_verification.json').write_text(json.dumps(result,indent=2))
    d.upload(c,record['job']+'/deployment_record.json',json.dumps(record,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['stage','status','launch','finalize']);args=parser.parse_args()
    ART.mkdir(exist_ok=True);d.ART=ART;d.RECORD=RECORD
    c=paramiko.SSHClient();c.load_system_host_keys()
    c.connect('10.12.92.139',port=2222,username='root',key_filename=str(d.ROOT.parent.parent/'zhongxin'),
        passphrase=getpass.getpass('SSH key passphrase: '),look_for_keys=False,allow_agent=False,timeout=20)
    try:globals()[args.action](c)
    finally:c.close()
