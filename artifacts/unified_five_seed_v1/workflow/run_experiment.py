"""Run the immutable experiment and record completion or failure."""
import datetime,json,os,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
out=root/'formal';status=root/'run_status.json'
def update(**values):
    values['updated_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    status.write_text(json.dumps(values,ensure_ascii=False,indent=2))
env=os.environ.copy();env['MPLCONFIGDIR']=str(root/'cache/matplotlib');env['XDG_CACHE_HOME']=str(root/'cache');env['PYTHONUNBUFFERED']='1'
command=[sys.executable,'-u','-m','lunarlander.study_unified','all','--output',str(out),'--workers','3']
update(state='running',pid=os.getpid(),command=command)
try:
    with (root/'formal.log').open('a',buffering=1) as log:
        child=subprocess.Popen(command,cwd=root/'source',env=env,stdout=log,stderr=subprocess.STDOUT)
        update(state='running',pid=os.getpid(),child_pid=child.pid,command=command)
        code=child.wait()
    update(state='completed' if code==0 else 'failed',pid=os.getpid(),returncode=code,command=command)
except BaseException as e:
    update(state='failed',pid=os.getpid(),error=repr(e));raise
