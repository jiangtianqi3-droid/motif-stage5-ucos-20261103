"""Start the independent background controller and open the local dashboard."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time
from urllib.request import urlopen
import webbrowser

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--no-browser',action='store_true')
parser.add_argument('--observe-only',action='store_true')
args=parser.parse_args()
url='http://127.0.0.1:8769'
def ready():
    try:
        with urlopen(url+'/api/status',timeout=3) as r:
            data=json.load(r)
        same_root=os.path.normcase(data.get('output_path','')).startswith(os.path.normcase(str(ROOT/'results'))+os.sep)
        return same_root and data.get('config',{}).get('bootstrap')==2000 and len(data.get('graphs',[]))==4
    except Exception: return False
if not ready():
    folder=ROOT/'results/controller'
    folder.mkdir(parents=True,exist_ok=True)
    log=(folder/'service.log').open('ab',buffering=0)
    executable=Path(sys.executable)
    if os.name=='nt' and executable.with_name('pythonw.exe').exists(): executable=executable.with_name('pythonw.exe')
    command=[str(executable),str(ROOT/'monitor/service.py')]+([] if args.observe_only else ['--auto'])
    if os.name=='nt':
        # Ask the Windows process provider to host the service independently of
        # the terminal/Codex job object. No scheduled task or boot trigger is added.
        ps='''$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false)
$cfg=ConvertFrom-Json ([Console]::In.ReadToEnd())
$startup=New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0;CreateFlags=[uint32]0x01000000}
$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$cfg.command;CurrentDirectory=$cfg.cwd;ProcessStartupInformation=$startup}
@{return_value=$r.ReturnValue;pid=$r.ProcessId}|ConvertTo-Json -Compress
'''
        result=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',ps],
            input=json.dumps(dict(command=subprocess.list2cmdline(command),cwd=str(ROOT))),
            capture_output=True,text=True,encoding='utf-8',creationflags=subprocess.CREATE_NO_WINDOW,timeout=20)
        try: launched=json.loads(result.stdout)
        except ValueError: raise SystemExit('后台启动失败：'+result.stderr)
        if launched.get('return_value')!=0: raise SystemExit('Windows 后台进程创建失败：'+str(launched))
        (folder/'host_launch.json').write_text(json.dumps(dict(**launched,method='Win32_Process.Create'),indent=2),encoding='utf-8')
    else:
        subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    for _ in range(30):
        if ready(): break
        time.sleep(.3)
    else: raise SystemExit('看板启动失败，请查看 results/controller/service.log')
if not args.no_browser: webbrowser.open(url)
print(url,flush=True)
