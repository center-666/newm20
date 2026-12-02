"""Read the existing V11 run via SSH/SFTP. No remote files/processes are changed."""
from pathlib import Path
import datetime
import getpass
import hashlib
import json
import posixpath
import stat
import paramiko

OUT = Path(__file__).resolve().parent
KEY = Path('C:/Users/zhongxin/shixidoc/zhongxin')
JOB = '/mnt/afs2/zxmulu/isaac/onepolicy_jobs/m20_v11_6d_20260921'
RELEASE = '/mnt/afs2/zxmulu/isaac/onepolicy_releases/m20_v11_6d_20260921'
client = paramiko.SSHClient()
client.load_system_host_keys()
known_hosts = Path.home() / '.ssh/known_hosts'
if known_hosts.is_file():
    client.load_host_keys(str(known_hosts))
client.connect('10.12.92.139', port=2222, username='root', key_filename=str(KEY),
               passphrase=getpass.getpass('SSH key passphrase: '), look_for_keys=False,
               allow_agent=False, timeout=15, banner_timeout=20)
sftp = client.open_sftp()
manifest = {'snapshot_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'job': JOB, 'release': RELEASE, 'files': []}

def fetch(remote, relative, tail=None):
    target = OUT / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    info = sftp.stat(remote)
    if tail is None:
        sftp.get(remote, str(target))
    else:
        with sftp.open(remote, 'rb') as source:
            source.seek(max(0, info.st_size - tail))
            target.write_bytes(source.read(tail))
    manifest['files'].append(dict(remote=remote, local=relative, remote_size=info.st_size,
                                 remote_mtime=info.st_mtime, downloaded_size=target.stat().st_size,
                                 sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    print(f'Collected {relative}: {target.stat().st_size:,} bytes', flush=True)

try:
    fetch(JOB + '/status_v11_8192.json', 'status.json')
    fetch(JOB + '/training_8192env_30000iter.log', 'training_tail.log', tail=150000)
    runs_root = JOB + '/training/logs/rsl_rl/M20-V11-Continuous-Landing'
    runs = sorted((entry for entry in sftp.listdir_attr(runs_root) if stat.S_ISDIR(entry.st_mode)),
                  key=lambda entry: entry.st_mtime)
    run = posixpath.join(runs_root, runs[-1].filename)
    manifest['run'] = run
    manifest['checkpoints'] = [dict(name=entry.filename, bytes=entry.st_size, mtime=entry.st_mtime)
                               for entry in sftp.listdir_attr(run) if entry.filename.startswith('model_')]
    for entry in sftp.listdir_attr(run):
        if entry.filename.startswith('events.out.tfevents'):
            fetch(posixpath.join(run, entry.filename), 'events/' + entry.filename)
    for name in ('env.yaml', 'agent.yaml'):
        fetch(run + '/params/' + name, name)
    package = RELEASE + '/source/rl_training/rl_training'
    for relative in (
        'tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/v11_continuous_env_cfg.py',
        'tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/rough_env_cfg.py',
        'tasks/manager_based/locomotion/velocity/mdp/curriculums.py',
        'tasks/manager_based/locomotion/velocity/mdp/v11_continuous.py',
        'tasks/manager_based/locomotion/velocity/mdp/v11_landing.py',
        'tasks/manager_based/locomotion/velocity/mdp/commands.py',
        'tasks/manager_based/locomotion/velocity/mdp/events.py',
        'v11_continuous_runner.py',
    ):
        fetch(package + '/' + relative, 'server_source/' + posixpath.basename(relative))
    command = ('date -Is; nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu '
               '--format=csv; ps -eo pid,etime,args | head -n 6')
    _, stdout, stderr = client.exec_command(command, timeout=20)
    (OUT / 'server_snapshot.txt').write_text(stdout.read().decode() + stderr.read().decode(), encoding='utf-8')
finally:
    (OUT / 'collection_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    sftp.close()
    client.close()
