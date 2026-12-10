"""Print a complete portable build plan; execute only with --execute."""
import argparse,json,os,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('--card',choices=['mi50','rx580'],required=True);p.add_argument('--rocm',type=Path,default=Path('/opt/rocm'));p.add_argument('--gcc-dir',default='/usr/lib/gcc/x86_64-linux-gnu/11');p.add_argument('--jobs',type=int,default=4);p.add_argument('--execute',action='store_true');a=p.parse_args()
 b=ROOT/'build'/a.card;s=b/'source';lib=b/'lib';arch='gfx906' if a.card=='mi50' else 'gfx803'
 flags=['-DCMAKE_BUILD_TYPE=Release','-DSTRATA_GEOMETRY=q4_lite','-DSTRATA_ISA_FLOOR=avx','-DSTRATA_HIP_GFX906=ON','-DCMAKE_HIP_ARCHITECTURES='+arch,'-DSTRATA_VERIFY_MAX_T=8','-DSTRATA_BUILD_TESTS=OFF','-DSTRATA_OWN_CPU_QUANT=ON','-DSTRATA_BUILD_INKLING=OFF','-DSTRATA_BUILD_INKLING2=OFF','-DCMAKE_CXX_COMPILER=/usr/bin/g++','-DCMAKE_HIP_COMPILER='+str(a.rocm/'lib/llvm/bin/clang++'),'-DCMAKE_HIP_FLAGS=--gcc-install-dir='+a.gcc_dir,'-DCMAKE_CXX_FLAGS=-include '+str(ROOT/'operators/hip62-extra-compat.hpp'),'-DCMAKE_PREFIX_PATH='+str(a.rocm)]
 cmds=[['cmake','-S',str(s),'-B',str(b/'cmake')]+flags,['cmake','--build',str(b/'cmake'),'--target','strata','-j',str(a.jobs)]]
 for name in ['hip_readonly_staging','hip_sysfs_meminfo','rx580_portable_gemm','register_gemm_typed']:
  cmds.append([str(a.rocm/'bin/hipcc'),'--offload-arch='+arch,'--gcc-install-dir='+a.gcc_dir,'-O3','-shared','-fPIC',str(ROOT/'operators'/(name+'.cpp')),'-ldl','-o',str(lib/(name+'.so'))])
 print(json.dumps({'card':a.card,'commands':cmds,'overlay':str(ROOT/'overlays'/a.card),'gpu_started':False,'execute':a.execute},indent=2))
 if not a.execute:return
 if os.name!='posix':raise SystemExit('Build requires Linux with matching HIP development libraries')
 if b.exists():raise SystemExit('Build directory exists; use a clean clone or preserve/rename it before a new attempt')
 shutil.copytree(ROOT/'upstream/engine',s);lib.mkdir()
 for x in (ROOT/'overlays'/a.card).glob('*.cu'):shutil.copy2(x,s/'src/kernels/cuda'/x.name)
 if a.card=='rx580':shutil.copy2(ROOT/'operators/kernels.cu',s/'src/prefill/kernels.cu')
 (b/'build-plan.json').write_text(json.dumps(cmds,indent=2))
 for i,c in enumerate(cmds):
  with (b/f'build-{i}.log').open('x') as log:subprocess.run(c,stdout=log,stderr=log,check=True)
if __name__=='__main__':main()
