"""Upload the manifest-defined release and launch its validated training worker."""
from pathlib import Path
import datetime
import getpass
import hashlib
import json
import shlex
import zipfile
import paramiko

PROJECT = Path(__file__).resolve().parents[1]
STAMP = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
NAME = 'onepolicy_stairfix_8192_' + STAMP
ARTIFACT = PROJECT / 'sim2sim_artifacts' / NAME
ARTIFACT.mkdir(exist_ok=False)
archive = ARTIFACT / 'source.zip'
files = []
for line in (PROJECT/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
    digest, name = line.split(maxsplit=1)
    assert hashlib.sha256((PROJECT/name).read_bytes()).hexdigest() == digest, name
    files.append(name)
with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as bundle:
    for name in files + ['SHA256SUMS']:
        bundle.write(PROJECT/name, name)
digest = hashlib.sha256(archive.read_bytes()).hexdigest()
client = paramiko.SSHClient()
client.load_host_keys(str(Path.home()/'.ssh/known_hosts'))
client.connect('10.12.92.139', port=2222, username='root',
               key_filename='C:/Users/zhongxin/shixidoc/zhongxin',
               passphrase=getpass.getpass('SSH key passphrase: '), look_for_keys=False, allow_agent=False, timeout=15)
sftp = client.open_sftp()
job = '/mnt/afs2/zxmulu/isaac/onepolicy_jobs/' + NAME
release = '/mnt/afs2/zxmulu/isaac/onepolicy_releases/' + NAME
try:
    sftp.mkdir(job)
    sftp.put(str(archive), job+'/source.zip')
    sftp.put(str(PROJECT/'scripts/tools/server_training.py'), job+'/bootstrap.py')
    info = dict(name=NAME, job=job, release=release, archive_sha256=digest,
                task='M20-OnePolicy-V11-History-v0',num_envs=8192,iterations=30000)
    (ARTIFACT/'deployment.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    (PROJECT/'sim2sim_artifacts/latest_deployment.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    # Only stop the user's precisely identified previous V11 training container.
    # Source, logs and checkpoints stay in place for comparison.
    command = 'docker inspect --format "{{.Config.Cmd}}" d2796926b3ab'
    _, out, err = client.exec_command(command)
    value = out.read().decode(); error = err.read().decode()
    if out.channel.recv_exit_status() != 0 or 'm20_v11_6d_20260921' not in value:
        raise RuntimeError('Old training container identity changed: '+error)
    _, out, err = client.exec_command('docker stop --time 60 d2796926b3ab', timeout=90)
    print(out.read().decode(),err.read().decode(),flush=True)
    assert out.channel.recv_exit_status() == 0
    deploy = ['python3',job+'/bootstrap.py','deploy','--job',job,'--archive',job+'/source.zip',
              '--sha256',digest,'--num-envs','8192','--iterations','30000']
    _, out, err = client.exec_command(shlex.join(deploy), timeout=90)
    stdout, stderr = out.read().decode(),err.read().decode()
    print(stdout,stderr,flush=True)
    (ARTIFACT/'launch_output.txt').write_text(stdout+stderr,encoding='utf-8')
    assert out.channel.recv_exit_status()==0
    print(json.dumps(info,indent=2),flush=True)
finally:
    sftp.close();client.close()
