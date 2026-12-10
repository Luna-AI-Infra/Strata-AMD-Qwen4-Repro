"""One explicit attempt, no service changes and no automatic retry."""
import argparse,json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('--card',choices=['mi50','rx580'],required=True);p.add_argument('--gpu',default='0');p.add_argument('--model',type=Path,required=True);p.add_argument('--runtime',type=Path,required=True);p.add_argument('--blas-dir',type=Path,default=Path('/opt/rocm/lib'));p.add_argument('--case',required=True);p.add_argument('--trace',action='store_true');p.add_argument('--input-length',type=int,choices=[10000,32768,131072,524288,1000000]);p.add_argument('--execute',action='store_true');a=p.parse_args()
 if a.input_length and (a.card!='mi50' or a.trace):p.error('Long-context replay is MI50 normal timing only; use a separate short trace')
 if not a.case.replace('-','').replace('_','').isalnum():p.error('case must be a simple unique label')
 c=json.loads((ROOT/'configs'/(a.card+'.json')).read_text());build=ROOT/'build'/a.card;dest=ROOT/'runs'/a.case
 env=dict(os.environ);env.update(c['environment'])
 env.update(Q4_CARD=a.card,Q4_SPEC=str(c['mtp_window']),Q4_USE_MTP='1',Q4_EXPERT_CACHE=str(c['expert_cache']),Q4_RESERVE=str(c['reserve_mib']),Q4_PCIE_FRAC='0',Q4_OPT_BINARY=str(build/'cmake/strata'),BENCH_ROOT=str(ROOT),BENCH_OUTPUT=str(dest),BENCH_RUNTIME=str(a.runtime.resolve()),BENCH_BUILD=str(build),BENCH_GPU=a.gpu,BENCH_MODEL=str(a.model.resolve()),BENCH_MTP=str(a.runtime.resolve()/'mtp'),BENCH_BLAS=str(a.blas_dir.resolve()),HSA_ENABLE_SDMA='1',LD_LIBRARY_PATH=str(a.blas_dir.resolve())+':/opt/rocm/lib',LD_PRELOAD=str(build/'lib/hip_sysfs_meminfo.so'))
 if a.card=='rx580':env['Q4_GEMM_SO']=str(build/'lib/register_gemm_typed.so')
 if a.input_length:env.update(BENCH_INPUT_LENGTH=str(a.input_length),Q4_EXPERT_CACHE='5200')
 env['BENCH_EXPECTED_SLOTS']=str(5568 if a.input_length else c['expected_slots'])
 cmd=[sys.executable,str(ROOT/'tools/run_case.py')]
 if a.trace:cmd=['/opt/rocm/bin/rocprof','--hip-trace','--roctx-trace','--stats','-o',str(dest/'trace.csv')]+cmd+['--trace-worker']
 print(json.dumps({'command':cmd,'case':str(dest),'normal_throughput':not a.trace,'gpu_started':False,'execute':a.execute,'expected_expert_slots':5568 if a.input_length else c['expected_slots'],'input_length':a.input_length},indent=2))
 if not a.execute:return
 if os.name!='posix':raise SystemExit('GPU replay requires Linux/HIP')
 if not any((d/'vendor').exists() and (d/'vendor').read_text().strip()=='0x1002' for d in Path('/sys/class/drm').glob('card[0-9]*/device')):raise SystemExit('No AMD device found; no GPU workload started')
 if subprocess.run(['fuser','/dev/kfd'],capture_output=True).returncode==0:raise SystemExit('A compute client is active; stop it yourself before benchmarking')
 for f in [Path(env['Q4_OPT_BINARY']),a.model,a.runtime/'pack/dense.bin',a.runtime/'trunk40.gguf',a.runtime/'mtp/dense.bin',build/'lib/hip_sysfs_meminfo.so']:
  if not f.is_file():raise SystemExit('Required input missing: '+str(f))
 for name in ['hip_readonly_staging','hip_sysfs_meminfo','rx580_portable_gemm','register_gemm_typed']:
  if not (build/'lib'/(name+'.so')).is_file():raise SystemExit('Required interposer missing: '+name)
 dest.mkdir(parents=True,exist_ok=False)
 with (dest/'driver.log').open('x') as log:
  proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=log,start_new_session=True)
  try:
   rc=proc.wait(timeout=21600 if a.input_length else 1800)
   if rc:raise RuntimeError('Workload failed: '+str(rc))
  except BaseException:
   if proc.poll() is None:
    os.killpg(proc.pid,signal.SIGTERM)
    try:proc.wait(timeout=10)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
   raise
if __name__=='__main__':main()
