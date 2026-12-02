import hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];ART=Path(__file__).parent;sys.path.insert(0,str(ROOT/'artifacts/stair_ascent_transfer_resume_20261125'));import deploy_resume as d
REC=json.loads((ART/'deployment_resume.json').read_text(encoding='utf-8-sig'));RELEASE=REC['release'];JOB=REC['job']
FILES=['source/rl_training/rl_training/v11_high_platform.py','source/rl_training/rl_training/v11_high_platform_core.py','source/rl_training/rl_training/v11_high_platform_cfg.py','source/rl_training/rl_training/v11_platform_training_env.py','scripts/tools/test_v11_platform_style.py','scripts/tools/test_v11_single_high_platform.py']
client=d.connect()
try:
 code=f'''import json,subprocess
names=[json.loads(x)['Names'] for x in subprocess.check_output(['docker','ps','--format','{{{{json .}}}}']).decode().splitlines()]
active=[n for n in names if n.startswith('zxmulu-m20-python')]
print(json.dumps(dict(active_training_containers=active)))'''
 status=d.remote_json(client,code);assert not status['active_training_containers'],status
 sftp=client.open_sftp();manifest=[]
 try:
  backup=JOB+'/source_before_revised_high_platform';
  try:sftp.mkdir(backup)
  except OSError:pass
  for rel in FILES:
   local=ROOT/rel;payload=local.read_bytes();compile(payload,rel,'exec') if rel.endswith('.py') else None
   remote=RELEASE+'/'+rel
   try:before=sftp.open(remote,'rb').read()
   except OSError:
    parent='/'.join(remote.split('/')[:-1]);parts=parent.split('/');cur=''
    for part in parts:
     cur+='/'+part
     try:sftp.stat(cur)
     except OSError:sftp.mkdir(cur)
    before=b''
   safe=rel.replace('/','__');f=sftp.open(backup+'/'+safe,'wb');f.write(before);f.close()
   tmp=remote+'.upload_revision';f=sftp.open(tmp,'wb');f.write(payload);f.close();sftp.posix_rename(tmp,remote)
   actual=hashlib.sha256(sftp.open(remote,'rb').read()).hexdigest();expected=hashlib.sha256(payload).hexdigest();assert actual==expected,(rel,actual,expected)
   manifest.append(dict(path=rel,before_sha256=hashlib.sha256(before).hexdigest(),after_sha256=actual))
 finally:sftp.close()
 report=dict(timestamp=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),task='revised high-platform style shaping',release=RELEASE,job=JOB,training_started=False,server_status=status,manifest=manifest)
 sftp=client.open_sftp();f=sftp.open(JOB+'/revised_high_platform_sync_20261127.json','w');f.write(json.dumps(report,indent=2));f.close();sftp.close()
 print(json.dumps(report,indent=2))
finally:client.close()
