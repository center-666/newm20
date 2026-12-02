"""Upload only the new task modules and run a short isolated Isaac check."""
import getpass
import hashlib
import json
from pathlib import Path
import shlex
import paramiko
import datetime
import sys

root=Path(__file__).resolve().parents[2]
remote='/mnt/afs2/zxmulu/isaac/onepolicy_releases/m20_v11_6d_20260921'
base='/mnt/afs2/zxmulu/isaac'
job=base+'/validation/v11_platform_foundation_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
files=['source/rl_training/rl_training/v11_platform_transition.py',
       'source/rl_training/rl_training/v11_stair_entry.py',
         'source/rl_training/rl_training/v11_terrain_tracker.py',
       'source/rl_training/rl_training/v11_stair_episode_metrics.py',
       'source/rl_training/rl_training/v11_high_platform_core.py',
       'source/rl_training/rl_training/v11_high_platform.py',
       'source/rl_training/rl_training/v11_high_platform_cfg.py',
       'source/rl_training/rl_training/v11_edge_geometry.py',
       'source/rl_training/rl_training/v11_platform_training_env.py',
       'source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/mdp/v11_continuous.py',
       'source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/mdp/perceptive_spatial.py',
       'source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/v11_platform_foundation_env_cfg.py',
       'scripts/tools/smoke_v11_platform_foundation.py', 'scripts/tools/test_v11_platform_transition.py',
       'scripts/tools/test_v11_single_high_platform.py']
client=paramiko.SSHClient();client.load_host_keys(str(Path.home()/'.ssh/known_hosts'))
client.connect('10.12.92.139',port=2222,username='root',
    key_filename='C:/Users/zhongxin/shixidoc/zhongxin',passphrase=getpass.getpass('SSH key passphrase: '),
    look_for_keys=False,allow_agent=False,timeout=15)
sftp=client.open_sftp()
try:
    try:sftp.mkdir(job)
    except OSError:sftp.stat(job)
    record=[]
    for name in files:
        data=(root/name).read_bytes()
        try:
            with sftp.open(remote+'/'+name,'rb') as f:old=f.read()
            with sftp.open(job+'/'+name.replace('/','__')+'.before','wb') as f:f.write(old)
        except FileNotFoundError:
            pass
        with sftp.open(remote+'/'+name,'wb') as f:f.write(data)
        record.append(dict(path=name,sha256=hashlib.sha256(data).hexdigest()))
    registration='source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/__init__.py'
    with sftp.open(remote+'/'+registration,'rb') as f:old=f.read()
    with sftp.open(job+'/registration.before.py','wb') as f:f.write(old)
    if b'M20-HighPlatform-V11-Foundation-v0' not in old:
        local=(root/registration).read_text(encoding='utf-8')
        block=local.split('# Independent task:',1)[1].split('##',1)[0]
        updated=old.decode().replace('from . import agents','from . import agents\n\n# Independent task:'+block,1)
        assert updated!=old.decode()
        with sftp.open(remote+'/'+registration,'wb') as f:f.write(updated.encode())
    with sftp.open(job+'/upload_manifest.json','w') as f:f.write(json.dumps(record,indent=2))
    if '--upload-only' in sys.argv:
        print(job,flush=True)
        raise SystemExit(0)
    code=f'''import sys,os,runpy
sys.path.insert(0,{remote+'/source/rl_training'!r})
sys.argv=[{remote+'/scripts/tools/smoke_v11_platform_foundation.py'!r},'--headless','--device','cuda:0','--output',{job+'/result.json'!r}]
runpy.run_path(sys.argv[0],run_name='__main__')
'''
    with sftp.open(job+'/launch.py','w') as f:f.write(code)
    launch=f'''import subprocess
from pathlib import Path
job=Path({job!r})
with (job/'runtime.log').open('wb') as out:
 p=subprocess.Popen(['bash',{base+'/run_m20_docker_v3.sh'!r},'python',str(job/'launch.py')],stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print(p.pid)
'''
    _,out,err=client.exec_command("python3 - <<'PY'\n"+launch+"\nPY")
    print(out.read().decode(),err.read().decode(),flush=True)
    assert out.channel.recv_exit_status()==0
    print(job,flush=True)
finally:
    sftp.close();client.close()
