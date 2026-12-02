"""Reconstruct approximate scalar curves from retained Docker console output.

Only values printed by the runner are restored; console output has limited
precision and omits scalars written exclusively to TensorBoard.
"""
from pathlib import Path
import datetime
import json
import re
import subprocess
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

ROOT=Path('/mnt/afs2/zxmulu/isaac/onepolicy_jobs/v11_platform_global4_20261116_203411/tensorboard_view')
CASES=(('782d5b8de782','Recovered_15000_console'),('92f2759867b0','Recovered_8000_console'))
ansi=re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
header=re.compile(r'Learning iteration\s+(\d+)\s*/')
metric=re.compile(r'^\s*([\w][\w/ .-]*?):\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*$')

def recover(container,name):
 dest=ROOT/name
 if dest.exists():raise RuntimeError(f'Refusing to overwrite {dest}')
 dest.mkdir();writer=EventFileWriter(str(dest));step=None;values={};total=0;first=None;last=None;timestamp=None
 def flush():
  nonlocal total,first,last
  if step is None or not values:return
  writer.add_event(Event(wall_time=timestamp or 0,step=step,summary=Summary(value=[
      Summary.Value(tag=k,simple_value=v) for k,v in values.items()])))
  total+=1;first=step if first is None else first;last=step
 proc=subprocess.Popen(['docker','logs','--timestamps',container],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',bufsize=1)
 for line in proc.stdout:
  line=ansi.sub('',line).strip('\r\n')
  prefix,sep,body=line.partition(' ')
  if not sep:continue
  try:when=datetime.datetime.fromisoformat(prefix.replace('Z','+00:00')).timestamp()
  except ValueError:continue
  m=header.search(body)
  if m:
   flush();step=int(m.group(1));timestamp=when;values={};continue
  m=metric.match(body)
  if step is not None and m:
   key=m.group(1).strip().replace(' ','_');values[key]=float(m.group(2))
 flush();rc=proc.wait();writer.flush();writer.close()
 if rc or total==0:raise RuntimeError(f'{container}: exit={rc}, records={total}')
 info={'source':'docker console; rounded printed values only','container':container,
       'first_iteration':first,'last_iteration':last,'iteration_records':total}
 (dest/'RECOVERY_METADATA.json').write_text(json.dumps(info,indent=2))
 print(name,json.dumps(info),flush=True)

for case in CASES:recover(*case)
