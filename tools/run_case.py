# -*- coding: utf-8 -*-
"""Q4-AMD-01: serial normal timing and separate HIP timeline, no retry."""
from pathlib import Path
import subprocess,os,json,time,signal,threading,queue,re,math,sys,ctypes
BASE=Path(os.environ['BENCH_ROOT']);E=Path(os.environ['BENCH_OUTPUT']);R=Path(os.environ['BENCH_RUNTIME']);BUILD=Path(os.environ['BENCH_BUILD']);CARD=os.environ['Q4_CARD'];VISIBLE=os.environ['BENCH_GPU']

def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2))
def telemetry():
 out=[]
 for d in sorted(Path('/sys/class/drm').glob('card[0-9]*/device')):
  if not re.fullmatch(r'card\d+',d.parent.name):continue
  if not (d/'vendor').exists() or (d/'vendor').read_text().strip()!='0x1002':continue
  i=int(d.parent.name[4:]);h=next((d/'hwmon').glob('hwmon*'))
  row={'card':i,'temp_c':int((h/'temp1_input').read_text())/1000,'power_w':int((h/'power1_average').read_text())/1e6,'power_cap_w':int((h/'power1_cap').read_text())/1e6,'vram_used':int((d/'mem_info_vram_used').read_text()),'busy_percent':int((d/'gpu_busy_percent').read_text())}
  assert all(math.isfinite(v) for v in row.values())
  for key in ('pp_dpm_sclk','pp_dpm_mclk'):
   f=d/key
   row[key]=[z.strip() for z in f.read_text().splitlines() if '*' in z] if f.exists() else None
  out.append(row)
 assert out,'No AMD telemetry devices available; refuse unmonitored inference'
 return out

def condition(label,profile=False):
 F=E/label;F.mkdir(exist_ok=False);q=queue.Queue();stop=threading.Event();start=time.time();p=None;over={};state={'status':'starting','profiler':profile,'instrumented':profile,'measurement_kind':'separate HIP trace' if profile else 'normal throughput','runs':[],'gpu':CARD,'temperature_stop_c':None,'power_stop':'110% cap sustained10s'}
 def persist():save(F/'result.json',state)
 args=[os.environ.get('Q4_OPT_BINARY',str(BUILD/'strata')),'--pack',str(R/'pack'),'--native',str(R/'trunk40.gguf'),'--native-dense-gguf',str(R/'trunk40.gguf'),'--ple-gguf',os.environ['BENCH_MODEL'],'--expert-profile',str(R/'expert-profile.bin'),'--expert-cache',os.environ.get('Q4_EXPERT_CACHE','auto'),'--prefill',os.environ.get('Q4_PREFILL','auto:8192' if CARD=='mi50' else '512'),'--max-context','8192','--kv','int8','--kv-resident','8192','--spec',os.environ.get('Q4_SPEC','2'),'--suffix-draft','0','--lookup-chain','0','--lookup-max-t','0','--vram-reserve-mib',os.environ.get('Q4_RESERVE','1024'),'--ple-io','ram','--greedy','--stop-eos','--gpu','0','--serve','--prompt-cache','0','--stats','--adapt-async',os.environ.get('Q4_ADAPT_ASYNC','0')]
 if os.environ.get('Q4_USE_MTP')=='1':args += ['--mtp',os.environ['BENCH_MTP'],'--mtp-max-t',os.environ.get('Q4_SPEC','2')]
 if os.environ.get('BENCH_INPUT_LENGTH'):
  args[args.index('--max-context')+1]='1001024';args += ['--mtp-window','32768']
 for key,flag in [('Q4_POOL_WORKERS','--pool-workers'),('Q4_POOL_TASKS','--pool-tasks')]:
  if key in os.environ:args += [flag,os.environ[key]]
 if 'Q4_PCIE_FRAC' in os.environ:args+=['--pcie-frac',os.environ['Q4_PCIE_FRAC']]
 perf_proc=None
 roctx=None
 if profile:
  os.environ['ROCR_VISIBLE_DEVICES']=VISIBLE;os.environ['HIP_VISIBLE_DEVICES']='0';os.environ['HSA_ENABLE_SDMA']=os.environ.get('Q4_SDMA','0')
  hip=ctypes.CDLL('/opt/rocm/lib/libamdhip64.so.6');assert hip.hipInit(0)==0
  roctx=ctypes.CDLL('/opt/rocm/lib/libroctx64.so.4')
  roctx.roctxRangePushA.argtypes=[ctypes.c_char_p];roctx.roctxMarkA.argtypes=[ctypes.c_char_p]
 save(F/'command.json',{'argv':args,'env':{'ROCR_VISIBLE_DEVICES':VISIBLE,'HIP_VISIBLE_DEVICES':'0','STRATA_NO_ARENA_THP':'1'},'mtp':os.environ.get('Q4_USE_MTP')=='1','cpu_isa':'avx','source_commit':'ac85058cad203cbd5aa2ea726fe2156a162eb0ef'});persist()
 try:
  assert profile or not subprocess.check_output(['fuser','/dev/kfd'],stderr=subprocess.DEVNULL).strip(),'Another compute client active'
 except subprocess.CalledProcessError:pass
 try:
  stderr=(F/'engine.log').open('x');env=dict(os.environ,ROCR_VISIBLE_DEVICES=VISIBLE,HIP_VISIBLE_DEVICES='0',STRATA_NO_ARENA_THP='1',HSA_ENABLE_SDMA=os.environ.get('Q4_SDMA','0'),TMPDIR=str(F),LD_PRELOAD=str(BUILD/'lib/hip_readonly_staging.so')+':'+os.environ.get('LD_PRELOAD',''))
  if CARD=='rx580':
   env['LD_LIBRARY_PATH']=os.environ['BENCH_BLAS']+':/opt/rocm/lib';env['STRATA_GFX803_PORTABLE_GEMM']='1';env['LD_PRELOAD']=str(BUILD/'lib/rx580_portable_gemm.so')+':'+env['LD_PRELOAD']
  if os.environ.get('Q4_GEMM_SO'):env['LD_PRELOAD']=os.environ['Q4_GEMM_SO']+':'+env['LD_PRELOAD']
  p=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stderr,text=True,bufsize=1,start_new_session=False,env=env)
  def pump():
   with (F/'protocol.log').open('x') as f:
    for line in p.stdout:f.write(line);f.flush();q.put(('line',line.strip()))
   q.put(('error','Engine stdout closed'))
  def monitor():
   try:
    check=0
    with (F/'resources.jsonl').open('x') as f:
     while not stop.wait(1) and p.poll() is None:
      now=time.monotonic();rows=telemetry()
      proc={};root=Path(f'/proc/{p.pid}')
      if root.exists():
       fields=(root/'stat').read_text().rsplit(')',1)[1].split();proc['cpu_user_ticks']=int(fields[11]);proc['cpu_system_ticks']=int(fields[12]);proc['clock_ticks_per_s']=os.sysconf('SC_CLK_TCK')
       for line in (root/'status').read_text().splitlines():
        if line.startswith('VmRSS:'):proc['rss_bytes']=int(line.split()[1])*1024
       blocked={}
       for t in (root/'task').iterdir():
        try:
         w=(t/'wchan').read_text().strip();blocked[w]=blocked.get(w,0)+1
        except (FileNotFoundError,ProcessLookupError):pass
       proc['thread_wchan_sample_counts']=blocked
       proc['kfd_evicted_ms']={x.parent.name:int(x.read_text()) for x in Path(f'/sys/class/kfd/kfd/proc/{p.pid}').glob('stats*/evicted_ms')}
      f.write(json.dumps({'epoch':time.time(),'gpus':rows,'process':proc})+'\n');f.flush()
      for a in rows:
       if a['power_w']>a['power_cap_w']*1.1:
        over.setdefault(a['card'],now)
        if now-over[a['card']]>=10:raise RuntimeError('Sustained power110%10s')
       else:over.pop(a['card'],None)
      text=(F/'engine.log').read_text(errors='replace')
      if re.search(r'CUDA error|HIP error|hipError|illegal memory access|out of memory|non.?finite [1-9]|non-finite logits|NaN detected|Inf detected|Traceback|allocator retr(?:y|ies) [1-9]',text,re.I):raise RuntimeError('Workload error; inspect engine.log')
      if now>=check:
       kernel=subprocess.check_output(['journalctl','-k','--since','@'+str(int(start)),'--no-pager','-o','cat'],timeout=6,text=True)
       if re.search(r'GPU reset|ring .*timeout|GPU fault|VM_L2_PROTECTION_FAULT|Out of memory: Killed|amdgpu.*failed',kernel,re.I):raise RuntimeError('New kernel GPU/OOM error')
       check=now+5
   except BaseException as exc:q.put(('error','Monitor: '+str(exc)))
  threading.Thread(target=pump,daemon=True).start();threading.Thread(target=monitor,daemon=True).start()
  def receive(deadline):
   while time.monotonic()<deadline:
    try:kind,text=q.get(timeout=.2)
    except queue.Empty:
     if p.poll() is not None:raise RuntimeError('Engine exited '+str(p.returncode))
     continue
    if kind=='error' or text.startswith('ERR'):raise RuntimeError(text)
    return text
   raise TimeoutError('Native protocol deadline')
  while not receive(time.monotonic()+240).startswith('READY '):pass
  save(F/'effective-env.json',{k:v for k,v in env.items() if (k.startswith('STRATA_') or k in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','HSA_ENABLE_SDMA','LD_PRELOAD','LD_LIBRARY_PATH')) and not re.search('KEY|TOKEN|SECRET|PASSWORD',k,re.I)});assert '-> 0 slots' not in (F/'engine.log').read_text(),'Invalid benchmark: auto cache zero slots';state['status']='running';state['startup_seconds']=time.time()-start;state['ready_gpus']=telemetry();persist()
  slot_match=re.search(r'->\s*(\d+) slots', (F/'engine.log').read_text())
  assert slot_match and int(slot_match.group(1))==int(os.environ['BENCH_EXPECTED_SLOTS']),'Cache slots differ from frozen protocol; preserve attempt and inspect available VRAM'
  jobs=[('warmup','math',32)]+([(f'context-{os.environ["BENCH_INPUT_LENGTH"]}','context-'+os.environ['BENCH_INPUT_LENGTH'],512)] if os.environ.get('BENCH_INPUT_LENGTH') else [(f'{ctx}-r{n}',ctx,128) for ctx in ('context_512','context_4096') for n in (1,2,3)])
  for name,prompt,limit in jobs:
   tokens=(BASE/'workloads'/(prompt+'.tokens')).read_text().strip();begin=time.monotonic();epoch=time.time();ids=[];first=None
   if roctx:roctx.roctxRangePushA(name.encode())
   p.stdin.write(f'GEN {limit} {tokens}\n');p.stdin.flush()
   while True:
    line=receive(time.monotonic()+240)
    if line.startswith('T '):
     if first is None:
      first=time.monotonic()
      if roctx:roctx.roctxMarkA((name+':first_token').encode())
     ids.append(int(line[2:]))
    elif line.startswith('DONE '):break
   if roctx:roctx.roctxRangePop()
   a=line.split();assert a[5]!='nonfinite', 'Non-finite output';assert int(a[1])==len(ids)>0;assert int(a[8])==0
   run={'name':name,'measured':name!='warmup','epoch_start':epoch,'epoch_end':time.time(),'wall_seconds':time.monotonic()-begin,'ttft_seconds':first-begin if first else None,'done_raw':line,'prompt_tokens':int(a[2]),'prompt_ms':float(a[3]),'decode_ms':float(a[4]),'output_tokens':len(ids),'prefill_tps':int(a[14])*1000/float(a[3]),'decode_tps':len(ids)*1000/float(a[4]),'output_ids':ids,'drafts_accepted':int(a[6]),'drafts_offered':int(a[7]),'draft_acceptance':int(a[6])/int(a[7]) if int(a[7]) else None,'use_mtp':os.environ.get('Q4_USE_MTP')=='1','mtp_window':int(os.environ.get('Q4_SPEC','2'))};state['runs'].append(run);persist()
  p.stdin.close();p.wait(timeout=90)
  if p.returncode:raise RuntimeError('Engine exit '+str(p.returncode))
  state['status']='passed';persist()
 except BaseException as exc:
  if p is not None and p.poll() is None:
   os.killpg(p.pid,signal.SIGTERM)
   try:p.wait(timeout=15)
   except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
  state.update(status='failed',error=str(exc));persist();save(E/'guard-stop.json',state);raise
 finally:
  stop.set()
  if perf_proc is not None and perf_proc.poll() is None:
   perf_proc.send_signal(signal.SIGINT)
   try:perf_proc.wait(timeout=30)
   except subprocess.TimeoutExpired:perf_proc.kill();perf_proc.wait()
 return state
if __name__=='__main__':
 condition('timeline' if '--trace-worker' in sys.argv else 'normal','--trace-worker' in sys.argv)
