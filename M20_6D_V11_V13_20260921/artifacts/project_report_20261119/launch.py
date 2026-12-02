import os,sys,runpy,json
from pathlib import Path
job=Path('/mnt/afs2/zxmulu/isaac/onepolicy_jobs/v11_platform_global4_20261116_203411/fresh_from_zero_reapply_20261118_222356');release=Path('/mnt/afs2/zxmulu/isaac/onepolicy_releases/m20_v11_6d_20260921');os.chdir(job)
source=str(release/'source/rl_training');sys.path.insert(0,source)
os.environ['PYTHONPATH']=source+os.pathsep+os.environ.get('PYTHONPATH','')
os.environ['PYTHONUNBUFFERED']='1'
script=release/'scripts/reinforcement_learning/rsl_rl/train.py';sys.path.insert(0,str(script.parent))
sys.argv=[str(script),'--task','M20-HighPlatform-V11-Foundation-v0','--headless','--device','cuda:0','--seed','42','--num_envs','8192','--max_iterations','30000','--run_name','v11_platform_fresh_reapply_20261118_222356']
print('TASK_RELEASE_SOURCE_ROOT',source,flush=True)
print('FRESH_START',json.dumps(sys.argv),flush=True)
runpy.run_path(str(script),run_name='__main__')
