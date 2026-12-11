"""Loopback dashboard and independent, checkpoint-aware experiment supervisor.

This controller stays outside the frozen experimental source fingerprint.
It never modifies experiment settings, metrics, query files or historical logs.
"""
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs, quote
from datetime import datetime
import argparse
import csv
import html
import io
import json
import os
import statistics
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'results'
STATIC = Path(__file__).resolve().parent/'static'
STATE = RESULTS/'controller'
STATE.mkdir(parents=True,exist_ok=True)
NO_WINDOW = getattr(subprocess,'CREATE_NO_WINDOW',0)


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):
        return {} if default is None else default


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(path)


def wsl_path(path):
    path = Path(path).resolve()
    return '/mnt/'+path.drive[0].lower()+path.as_posix()[2:] if os.name=='nt' else str(path)


def live_worker(status):
    """Validate PID, command AND cwd; never trust an old status file alone."""
    pid = status.get('pid')
    if not isinstance(pid,int) or pid<=0:
        return False
    expected = wsl_path(ROOT)
    probe = ('import os,json; from pathlib import Path; p=Path("/proc/'+str(pid)+'"); '
             'print(json.dumps({"cwd":os.readlink(p/"cwd"),"cmd":(p/"cmdline").read_bytes().decode().split(chr(0))}))')
    try:
        command = ['wsl','-d','Ubuntu-24.04','--','/usr/bin/python3','-c',probe] if os.name=='nt' else [sys.executable,'-c',probe]
        result = subprocess.run(command,capture_output=True,timeout=10,creationflags=NO_WINDOW)
        rec = json.loads(result.stdout.decode('utf-8'))
        return rec['cwd']==expected and 'p2f.run' in rec['cmd'] and any(x in rec['cmd'] for x in ('--smoke','--full','--pilot'))
    except (OSError,ValueError,subprocess.TimeoutExpired):
        return False


def tail(path, limit=100):
    try:
        with Path(path).open('rb') as stream:
            stream.seek(max(0,Path(path).stat().st_size-180000))
            text = stream.read().decode('utf-8',errors='replace')
        return '\n'.join(text.splitlines()[-limit:])
    except OSError:
        return ''


def latest_log():
    logs = list((RESULTS/'logs').glob('*.log'))
    return max(logs,key=lambda p:p.stat().st_mtime) if logs else None


def output_dir(status):
    return RESULTS/str(status.get('run_id',''))/str(status.get('mode','full'))


def validation_failure(text):
    return any(word in text.lower() for word in ('ceiling','mismatch','logits','leak','budget exceeded',
        'out of memory','forbidden','frozen weights changed','invalid evidence','cache changed'))


def finished(status):
    if status.get('mode') not in ('full','pilot') or status.get('state')!='complete':
        return False
    summary = read(output_dir(status)/'summary.json')
    cfg = read(ROOT/'configs/fixed.json')
    count = sum(len(list((output_dir(status)/g/'queries').glob('*.json'))) for g in cfg['datasets'])
    expected=sum(status.get('planned_queries',cfg['datasets']).values())
    return summary.get('complete') is True and count==expected


class Runner:
    def __init__(self, enabled):
        self.enabled = enabled
        self.lock = threading.Lock()
        self.child = None
        self.child_log = None
        self.active = False
        self.attached = False
        self.attempts = 0
        self.next_attempt = 0.
        self.message = '正在连接实验进程'
        self.last_failure = ''
        self.launch_time = None
        self.initialized = False

    def record(self,event,**kwargs):
        rec = dict(time=datetime.now().astimezone().isoformat(),event=event,**kwargs)
        with (STATE/'events.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(rec,ensure_ascii=False)+'\n')

    def command(self,status):
        profile=read(ROOT/'configs/pilot.json')
        is_pilot=profile.get('enabled',False)
        gate = RESULTS/str(status.get('run_id',''))/'smoke/verified.json'
        # A profile switch first reruns smoke; never resume the old full schedule.
        compatible=status.get('mode') in ('smoke','pilot') if is_pilot else status.get('mode') in ('smoke','full')
        if gate.exists() and not status.get('error') and compatible:
            command = ['bash',wsl_path(ROOT/'scripts/run.sh'),'-m','p2f.run','--pilot' if is_pilot else '--full']
            return ['wsl','-d','Ubuntu-24.04','--']+command if os.name=='nt' else command
        executable = str(Path(sys.executable).with_name('python.exe')) if os.name=='nt' else sys.executable
        return [executable,str(ROOT/'scripts/run_all.py')]

    def start_child(self,status):
        stamp = datetime.now().strftime('%Y%m%dT%H%M%S%f')
        log_path = RESULTS/'logs'/('background_'+stamp+'.log')
        log_path.parent.mkdir(exist_ok=True)
        self.child_log = log_path.open('ab',buffering=0)
        command = self.command(status)
        self.child = subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,
            stdout=self.child_log,stderr=subprocess.STDOUT,creationflags=NO_WINDOW)
        self.active,self.attached = True,False
        self.launch_time = time.time()
        self.message = '后台执行中，检查点按运行版本复用'
        self.record('worker_started',host_pid=self.child.pid,command=command,log=str(log_path))

    def resume(self):
        with self.lock:
            self.enabled = True
            self.attempts = 0
            self.next_attempt = 0
            self.last_failure = ''
            self.record('resume_requested')
        return dict(ok=True,message='已启用后台自动执行；已有进程会继续使用')

    def snapshot(self):
        with self.lock:
            return dict(enabled=self.enabled,active=self.active,attached=self.attached,
                        attempts=self.attempts,message=self.message,last_failure=self.last_failure,
                        next_attempt=self.next_attempt,service_pid=os.getpid())

    def loop(self):
        while True:
            try:
                self.tick()
            except Exception as exc:
                self.last_failure = repr(exc)
                self.record('controller_error',error=repr(exc))
            time.sleep(4)

    def tick(self):
        status = read(RESULTS/'status.json')
        if not self.initialized and status.get('state')=='failed' and validation_failure(status.get('error','')):
            self.enabled,self.active,self.initialized=False,False,True
            self.last_failure=status['error']
            self.message='校验未通过，已停止自动重试'
            self.record('validation_failure_stopped',error=self.last_failure)
            return
        if status.get('mode') in ('full','pilot') and status.get('elapsed_seconds') is not None and status.get('resources',{}).get('wall_time'):
            timing_path=STATE/(str(status['run_id'])+'_timing.json')
            timing=read(timing_path)
            start=status['resources']['wall_time']-status['elapsed_seconds']
            if not timing or start<timing['started']:
                write(timing_path,dict(run_id=status['run_id'],started=start))
        alive = live_worker(status)
        with self.lock:
            if finished(status):
                self.active,self.enabled = False,False
                self.message = '全部实验与报告已完成'
                if self.child_log:
                    self.child_log.close()
                    self.child_log = None
                if not (STATE/'completed.json').exists() or read(STATE/'completed.json').get('run_id')!=status.get('run_id'):
                    self.record('experiment_complete',run_id=status.get('run_id'))
                    write(STATE/'completed.json',dict(run_id=status.get('run_id'),time=time.time(),report=str(output_dir(status)/'report_p2_fidelity_and_pcst_decision.md')))
                self.initialized = True
                return
            if alive:
                self.active = True
                self.attached = self.child is None
                self.message = '后台自动运行中' if self.child else '已接管现有实验，支持断点恢复'
                if not self.initialized:
                    self.record('existing_worker_adopted',linux_pid=status['pid'],run_id=status.get('run_id'))
                self.initialized = True
                return
            if self.child and self.child.poll() is None:
                self.active = True
                self.message = '正在加载模型与校验冻结资产'
                return
            exited = self.child is not None or (self.initialized and self.active)
            if self.child:
                code = self.child.poll()
                self.record('worker_exited',exit_code=code)
                self.child = None
                if self.child_log:
                    self.child_log.close()
                    self.child_log = None
            self.active = False
            self.initialized = True
            if not self.enabled:
                self.message = '后台执行已停止；点击继续可从检查点恢复'
                return
            if exited:
                error = status.get('error','')
                last_lines = '\n'.join(tail(latest_log(),5).splitlines()[-2:])
                text = (error or last_lines).lower()
                if validation_failure(text):
                    self.enabled = False
                    self.last_failure = error or last_lines or '实验校验失败，详情见日志'
                    self.message = '校验未通过，已停止自动重试'
                    self.record('validation_failure_stopped',error=self.last_failure)
                    return
                self.attempts += 1
                if self.attempts>3:
                    self.enabled = False
                    self.message = '连续恢复失败，已保留日志'
                    self.last_failure = error
                    self.record('retry_limit_reached',error=error)
                    return
                self.next_attempt = time.time()+min(60,10*self.attempts)
                self.message = '进程已退出，准备从原子检查点恢复'
                self.record('resume_scheduled',attempt=self.attempts,after=self.next_attempt,error=error)
            if time.time()>=self.next_attempt:
                self.start_child(status)


def progress(runner):
    status = read(RESULTS/'status.json')
    cfg = read(ROOT/'configs/fixed.json')
    base = RESULTS/str(status.get('run_id',''))
    profile=read(ROOT/'configs/pilot.json')
    is_pilot=profile.get('enabled',False)
    data_mode='pilot' if is_pilot else 'full'
    controller=runner.snapshot()
    rows = []
    for graph,total in cfg['datasets'].items():
        total=profile['queries_per_graph'] if is_pilot else total
        folder = base/data_mode/graph
        files = list((folder/'queries').glob('*.json'))
        times = sorted(p.stat().st_mtime for p in files)
        count = len(files)
        span = times[-1]-times[-min(12,count)] if count>=2 else 0
        speed = (min(12,count)-1)/span if span>0 else None
        row = dict(name=graph,total=total,completed=count,percent=100*count/total,
            state='complete' if (folder/'completed.json').exists() else 'running' if status.get('dataset')==graph and status.get('mode')==data_mode and controller['active'] else 'paused' if count else 'waiting',
            eta_seconds=(total-count)/speed if speed and controller['active'] else None,
            baseline=read(folder/'baseline_mrr.json').get('selected_mrr'))
        rows.append(row)
    total = sum(r['total'] for r in rows)
    count = sum(r['completed'] for r in rows)
    smoke_gate = read(base/'smoke/verified.json')
    report = base/data_mode/'report_p2_fidelity_and_pcst_decision.md'
    report_mode = data_mode if report.exists() else 'smoke' if (base/'smoke/report_p2_fidelity_and_pcst_decision.md').exists() else None
    metrics = read(base/data_mode/'summary.json')
    artifact_names = ['summary.json','main_table.csv','paired_differences.csv','ablation_table.csv',
                      'budget_table.csv','pressure_table.csv','random_variance.csv','per_query_metrics.csv','provenance.json',
                      'forecast.json','forecast_population_estimates.csv','forecast_paired_differences.csv']
    artifacts = [dict(name=name,url='/download?file='+quote(str((base/data_mode/name).relative_to(ROOT)).replace('\\','/')))
                 for name in artifact_names if (base/data_mode/name).exists()]
    resources = status.get('resources',{})
    state = 'complete' if finished(status) else 'running' if controller['active'] else 'attention' if controller['last_failure'] else 'starting'
    timing=read(STATE/(str(status.get('run_id',''))+'_timing.json'))
    end=resources.get('wall_time',time.time()) if state in ('complete','attention') else time.time()
    elapsed=max(0,end-timing['started']) if timing else status.get('elapsed_seconds')
    return dict(state=state,controller=controller,experiment=status,graphs=rows,total=total,completed=count,
        percent=100*count/total,smoke_passed=bool(smoke_gate.get('stage_one') and smoke_gate.get('stage_two')),
        smoke_count=sum(smoke_gate.get('counts',{}).values()),resources=resources,
        report_mode=report_mode,report_url='/report' if report_mode else None,
        artifacts=artifacts,decision=metrics.get('decision',{}),
        updated_at=datetime.now().astimezone().isoformat(),observed_at=resources.get('wall_time'),
        historical_errors=len(list((RESULTS/'errors').glob('*'))),
        config=dict(budget=cfg['budget'],budgets=cfg['budgets'],bootstrap=cfg['bootstrap'],llm_api_requests=0),
        output_path=str(base/data_mode),elapsed_seconds=elapsed,study_mode=data_mode,auto_full=not is_pilot)


def markdown_document(text):
    """Safe, minimal renderer for generated tables, headings and code fences."""
    lines,out,in_code,in_table = text.splitlines(),[],False,False
    for line in lines:
        if line.startswith('```'):
            if in_table: out.append('</tbody></table></div>'); in_table=False
            out.append('</code></pre>' if in_code else '<pre><code>')
            in_code=not in_code
            continue
        if in_code:
            out.append(html.escape(line)+'\n')
            continue
        if line.startswith('|'):
            cells=line.strip('|').split('|')
            if all(set(c.strip())<=set('-: ') for c in cells): continue
            if not in_table:
                out.append('<div class="table-scroll"><table><tbody>'); in_table=True
            out.append('<tr>'+''.join('<td>'+html.escape(c.strip())+'</td>' for c in cells)+'</tr>')
            continue
        if in_table: out.append('</tbody></table></div>'); in_table=False
        if line.startswith('#'):
            level=min(6,len(line)-len(line.lstrip('#')))
            out.append(f'<h{level}>'+html.escape(line[level:].strip())+f'</h{level}>')
        elif line.strip(): out.append('<p>'+html.escape(line)+'</p>')
    if in_table: out.append('</tbody></table></div>')
    if in_code: out.append('</code></pre>')
    return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>MOTIF 实验报告</title><link rel="stylesheet" href="/style.css"><body class="report-body"><a href="/">返回进度看板</a><main class="report-content">'+''.join(out)+'</main></body></html>'


def handler_for(runner,port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass

        def send(self,data,mime='application/json; charset=utf-8',status=200,extra=None):
            if not isinstance(data,bytes): data=data.encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type',mime)
            self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            if extra:
                for key,value in extra.items(): self.send_header(key,value)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            parsed=urlparse(self.path)
            try:
                if parsed.path=='/api/status':
                    self.send(json.dumps(progress(runner),ensure_ascii=False)); return
                if parsed.path=='/api/log':
                    file=latest_log()
                    self.send(json.dumps(dict(file=file.name if file else None,text=tail(file) if file else ''),ensure_ascii=False)); return
                if parsed.path=='/report':
                    rec=progress(runner)
                    if not rec['report_mode']: self.send('报告尚未生成','text/plain; charset=utf-8',404); return
                    status=rec['experiment']
                    file=RESULTS/status['run_id']/rec['report_mode']/'report_p2_fidelity_and_pcst_decision.md'
                    self.send(markdown_document(file.read_text(encoding='utf-8')),'text/html; charset=utf-8'); return
                if parsed.path=='/download':
                    relative=parse_qs(parsed.query).get('file',[''])[0]
                    file=(ROOT/relative).resolve()
                    allowed=file.is_relative_to(RESULTS.resolve()) and file.suffix in ('.json','.csv','.md','.log','.npz','.txt')
                    if not allowed or not file.is_file(): self.send('文件不可用','text/plain; charset=utf-8',404); return
                    self.send(file.read_bytes(),'application/octet-stream',extra={'Content-Disposition':"attachment; filename*=UTF-8''"+quote(file.name)}); return
                files={'/':'index.html','/app.js':'app.js','/style.css':'style.css'}
                if parsed.path in files:
                    mime='text/html' if parsed.path=='/' else 'text/javascript' if parsed.path.endswith('.js') else 'text/css'
                    self.send((STATIC/files[parsed.path]).read_bytes(),mime+'; charset=utf-8'); return
                self.send('Not found','text/plain',404)
            except (OSError,ValueError,KeyError) as exc:
                self.send(json.dumps(dict(error=str(exc)),ensure_ascii=False),status=500)

        def do_POST(self):
            origin=self.headers.get('Origin','')
            host=self.headers.get('Host','')
            if host not in (f'127.0.0.1:{port}',f'localhost:{port}') or origin not in (f'http://127.0.0.1:{port}',f'http://localhost:{port}'):
                self.send('{"error":"origin rejected"}',status=403); return
            if self.path=='/api/resume': self.send(json.dumps(runner.resume(),ensure_ascii=False)); return
            self.send('{}',status=404)
    return Handler


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8769)
    parser.add_argument('--auto',action='store_true')
    args=parser.parse_args()
    runner=Runner(args.auto)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),handler_for(runner,args.port))
    write(STATE/'service.json',dict(pid=os.getpid(),url=f'http://127.0.0.1:{args.port}',started=time.time()))
    runner.record('service_started',pid=os.getpid(),port=args.port)
    threading.Thread(target=runner.loop,daemon=True).start()
    server.serve_forever(poll_interval=.5)


if __name__=='__main__':
    sys.stdout=sys.stderr=(STATE/'service.log').open('a',encoding='utf-8',buffering=1)
    main()
