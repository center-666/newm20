"""Inventory and remove explicitly named smoke-test outputs under zxmulu."""
import sys
import resume_platform_credit as d

def main():
 c=d.connect()
 try:
  d.remote_python(c,f'''
from pathlib import Path
import os,shutil
base=Path('/mnt/afs2/zxmulu').resolve()
roots=[base/'isaac/onepolicy_jobs',base/'isaac/validation',base/'isaac/logs']
remove={('--delete' in sys.argv)!r}
found=[]
for root in roots:
 if not root.is_dir():continue
 for path,dirs,files in os.walk(root,followlinks=False):
  parent=Path(path)
  for name in list(dirs):
   p=parent/name
   if 'smoke' in name.lower() and not p.is_symlink():
    resolved=p.resolve();assert base in resolved.parents
    found.append(p);dirs.remove(name)
  for name in files:
   if 'smoke' in name.lower():
    p=parent/name
    if p.is_symlink():continue
    resolved=p.resolve();assert base in resolved.parents
    # Only generated artifacts, never scripts, source or documentation.
    if p.suffix.lower() in ('.pt','.json','.log','.out') or name.startswith('events.out.tfevents.'):
     found.append(p)
short_run=base/'isaac/onepolicy_jobs/v11_platform_global4_20261116_203411/logs/rsl_rl/M20-V11-Platform-Foundation/2026-11-17_11-03-51_v11_platform_skill_20261117_190252'
if short_run.is_dir():
 resolved=short_run.resolve();assert base in resolved.parents
 found.append(short_run)
link=base/'isaac/onepolicy_jobs/v11_platform_global4_20261116_203411/tensorboard_view/high_platform_skill_latest'
if remove and link.is_symlink() and link.resolve()==short_run.resolve():
 link.unlink();print('REMOVED_SHORT_RUN_LINK',link)
for p in found:
 size=sum(x.stat().st_size for x in p.rglob('*') if x.is_file() and not x.is_symlink()) if p.is_dir() else p.stat().st_size
 print('SMOKE_OUTPUT',p,size)
 if remove:
  if p.is_dir():shutil.rmtree(p)
  else:p.unlink()
print('TOTAL',len(found),'DELETED',remove)
''',timeout=180)
 finally:c.close()

if __name__=='__main__':main()
