from pathlib import Path
import json,subprocess

job=Path(__JOB__).resolve()
name=__NAME__
assert job.parent==Path('/mnt/afs2/zxmulu/isaac/onepolicy_jobs').resolve()
stopped=[]
for cid in subprocess.check_output(['docker','ps','-q'],text=True).split():
    info=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
    if str(job/'launch.py') in ' '.join(info['Config'].get('Cmd',[])):
        subprocess.run(['docker','stop','--time','30',cid],check=True,stdout=subprocess.PIPE)
        assert not json.loads(subprocess.check_output(['docker','inspect',cid]))[0]['State']['Running']
        stopped.append(info['Name'])
archive=job/'initial_target40000'
archive.mkdir(exist_ok=False)
for filename in ('launch.py','training.log'):
    p=job/filename
    if p.exists():p.rename(archive/filename)
runbase=job/'logs/rsl_rl/M20-V11-Platform-Foundation'
for p in runbase.glob('*'+name):
    assert p.parent==runbase and not p.is_symlink()
    destination=p.with_name(p.name+'_superseded_target40000')
    assert not destination.exists()
    p.rename(destination)
print(json.dumps(dict(stopped=stopped,startup_archive=str(archive))))
