"""Inventory and expose available comparison event files."""
import json
import sys
from pathlib import Path
import resume_platform_credit as d

def main():
 c=d.connect()
 try:
  if '--recover-console' in sys.argv:
   source=Path(__file__).with_name('recover_console_tensorboard.py').read_bytes()
   target=d.JOB+'/recover_console_tensorboard.py'
   s=c.open_sftp()
   try:
    with s.open(target,'wb') as f:f.write(source)
   finally:s.close()
   out=d.run_remote_command(c,[d.BASE+'/envs/m20_project_py311/bin/python',target],timeout=300)
   print(out,flush=True)
   return
  if '--link-v11' in sys.argv:
   d.remote_python(c,'''
from pathlib import Path
base=Path('/mnt/afs2/zxmulu/isaac');view=base/'onepolicy_jobs/v11_platform_global4_20261116_203411/tensorboard_view'
run=base/'onepolicy_jobs/m20_v11_6d_20260921/training/logs/rsl_rl/M20-V11-Continuous-Landing/2026-11-15_04-25-20_v11_6d_env8192_fresh_30000'
assert list(run.glob('events.out.tfevents.*'))
link=view/'V11_original'
if not link.is_symlink() and not link.exists():link.symlink_to(run,target_is_directory=True)
assert link.is_symlink() and link.resolve()==run.resolve()
print('V11_LINK',link,'->',run)
''')
   return
  if '--logs' in sys.argv:
   d.remote_python(c,'''
import subprocess,json
for prefix in ('782d5b8de782','92f2759867b0'):
 r=subprocess.run(['docker','inspect',prefix],capture_output=True,text=True)
 if r.returncode:print('CONTAINER_MISSING',prefix);continue
 a=json.loads(r.stdout)[0]
 from pathlib import Path
 p=Path(a.get('LogPath',''))
 print('CONTAINER_LOG',prefix,'status',a['State']['Status'],'path',p,'exists',p.is_file(),'bytes',p.stat().st_size if p.is_file() else 0)
 r=subprocess.run(['docker','logs','--tail','10',prefix],capture_output=True,text=True)
 print('TAIL',(r.stdout+r.stderr)[-1600:])
''',timeout=120)
   return
  if '--sample-logs' in sys.argv:
   d.remote_python(c,'''
import subprocess,re
for cid in ('782d5b8de782','92f2759867b0'):
 p=subprocess.run(['docker','logs','--tail','300',cid],capture_output=True,text=True)
 lines=(p.stdout+'\\n'+p.stderr).splitlines()
 print('CONTAINER',cid)
 for line in lines:
  if any(x in line for x in ('iteration','Iteration','Episode_Reward','Mean reward','HighPlatform/25cm')):
   print(line)
''',timeout=120)
   return
  d.remote_python(c,'''
from pathlib import Path
import os,json
base=Path('/mnt/afs2/zxmulu/isaac');job=base/'onepolicy_jobs/v11_platform_global4_20261116_203411';view=job/'tensorboard_view'
for root in [base/'onepolicy_jobs',base/'validation']:
 for path,dirs,files in os.walk(root,followlinks=False):
  events=[f for f in files if f.startswith('events.out.tfevents.')]
  if events:
   p=Path(path);print('EVENT_DIR',p,[(n,(p/n).stat().st_size) for n in events])
print('VIEW')
for p in view.iterdir():print('LINK',p,'->',p.resolve() if p.is_symlink() else 'directory')
''',timeout=180)
 finally:c.close()

if __name__=='__main__':main()
