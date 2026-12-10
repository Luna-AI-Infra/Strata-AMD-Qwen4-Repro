import argparse,json,os,subprocess,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--mtp',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--execute',action='store_true');a=p.parse_args();out=a.output.resolve();tools=ROOT/'upstream/terminal/tools'
 cmds=[[sys.executable,str(tools/'qwen4_split_gguf.py'),'--gguf',str(a.model.resolve()),'--out',str(out/'trunk40.gguf')],[sys.executable,str(tools/'iq_pack.py'),'--gguf',str(out/'trunk40.gguf'),'--out',str(out/'pack'),'--compat-bf16'],[sys.executable,str(tools/'make_profile.py'),'--no-base','--n-layer','40','--n-expert','256','--out',str(out/'expert-profile.bin')],[sys.executable,str(ROOT/'tools/qwen4_mtp_q4_rt.py'),'--gguf',str(a.mtp.resolve()),'--out',str(out/'mtp'),'--allow-dense-requantization','--reuse-main-embedding-head']]
 print(json.dumps({'commands':cmds,'gpu_started':False,'execute':a.execute},indent=2))
 if not a.execute:return
 if out.exists():raise SystemExit('Output already exists; preserve the old attempt instead of overwriting it')
 models=json.loads((ROOT/'models.json').read_text())
 for file in [a.model,a.mtp]:
  spec=next(x for x in models['files'] if x['name']==file.name);h=hashlib.sha256()
  with file.open('rb') as f:
   for x in iter(lambda:f.read(16<<20),b''):h.update(x)
  assert file.stat().st_size==spec['bytes'] and h.hexdigest()==spec['expected_sha256'],file.name
 out.mkdir(parents=True);env=dict(os.environ,STRATA_QWEN4_TOOLS=str(tools),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 for i,c in enumerate(cmds):
  with (out/f'prepare-{i}.log').open('x') as log:subprocess.run(c,env=env,stdout=log,stderr=log,check=True)
if __name__=='__main__':main()
