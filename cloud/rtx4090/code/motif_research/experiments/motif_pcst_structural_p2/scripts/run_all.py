"""Run tests, both-stage 4x20 smoke, then immediately start the full suite."""
from pathlib import Path
import subprocess
import sys
from datetime import datetime
import json

root = Path(__file__).resolve().parents[1]
if sys.platform=='win32':
    drive = root.drive[0].lower()
    linux = '/mnt/'+drive+root.as_posix()[2:]
    command = ['wsl','-d','Ubuntu-24.04','--','bash',linux+'/scripts/run.sh']
else:
    command = ['bash',str(root/'scripts/run.sh')]
logs = root/'results/logs'
logs.mkdir(parents=True,exist_ok=True)
stamp = datetime.now().strftime('%Y%m%dT%H%M%S')
with (logs/(stamp+'.log')).open('w',encoding='utf-8',buffering=1) as log:
    stages = [['-m','unittest','discover','-s','tests','-v'],['-m','p2f.run','--smoke']]
    if '--smoke-only' not in sys.argv:
        profile=json.loads((root/'configs/pilot.json').read_text(encoding='utf-8')) if (root/'configs/pilot.json').exists() else {}
        stages.append(['-m','p2f.run','--pilot' if profile.get('enabled') else '--full'])
    for args in stages:
        log.write('STAGE '+str(args)+'\n')
        process = subprocess.Popen(command+args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                   text=True,encoding='utf-8',errors='replace',bufsize=1)
        for line in process.stdout:
            log.write(line)
            print(line,end='',flush=True)
        result = process.wait()
        if result:
            log.write('FAILED exit='+str(result)+'\n')
            raise SystemExit(result)
