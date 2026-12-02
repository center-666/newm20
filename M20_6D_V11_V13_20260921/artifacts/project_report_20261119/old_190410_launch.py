import os,sys,runpy,json,traceback
from pathlib import Path
job=Path('/mnt/afs2/zxmulu/isaac/onepolicy_jobs/v11_platform_8192_20261118_190410');project=Path('/mnt/afs2/zxmulu/isaac/onepolicy_releases/m20_v11_6d_20260921');os.chdir(job)
source=str(project/'source/rl_training');sys.path.insert(0,source)
os.environ['PYTHONPATH']=source+os.pathsep+os.environ.get('PYTHONPATH','');os.environ['PYTHONUNBUFFERED']='1'
script=project/'scripts/reinforcement_learning/rsl_rl/train.py';sys.path.insert(0,str(script.parent))
sys.argv=[str(script),'--task','M20-HighPlatform-V11-Foundation-v0','--headless','--device','cuda:0','--seed','42','--num_envs','8192','--max_iterations','30000','--run_name','v11_platform_fresh']
print('FRESH_START',json.dumps(sys.argv),flush=True)
try:runpy.run_path(str(script),run_name='__main__')
except BaseException as error:
 traceback.print_exc();(job/'exit.json').write_text(json.dumps(dict(state='FAILED',error=repr(error))));raise
else:(job/'exit.json').write_text(json.dumps(dict(state='COMPLETED')))
