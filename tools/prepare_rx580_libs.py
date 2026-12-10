from pathlib import Path,PurePosixPath
import urllib.request,json,hashlib,tarfile,shutil
P=Path(__file__).resolve().parents[1]/'dependencies/cache';P.mkdir(parents=True,exist_ok=True);repo='woodrex/rocm612-gfx803';m=json.loads((P.parent/'gfx803-image-manifest.json').read_text());digest='sha256:7e6040aaa704b8146d9f63d80935f0bd97ad931b86494ef2d9cfa06100629fce';f=P/'rocblas-gfx803-layer.tar.gz'
token=json.load(urllib.request.urlopen('https://auth.docker.io/token?service=registry.docker.io&scope=repository:'+repo+':pull',timeout=20))['token']
req=urllib.request.Request('https://registry-1.docker.io/v2/'+repo+'/blobs/'+digest,headers={'Authorization':'Bearer '+token})
h=hashlib.sha256();n=0
with urllib.request.urlopen(req,timeout=60) as r,f.open('xb') as out:
 while True:
  b=r.read(4<<20)
  if not b:break
  out.write(b);h.update(b);n+=len(b)
assert h.hexdigest()==digest.split(':')[1]
print('Layer verified',n,flush=True)
selected=[];O=P/'extracted';O.mkdir(exist_ok=True)
with tarfile.open(f,'r:gz') as t:
 for a in t:
  p=PurePosixPath(a.name)
  if p.is_absolute() or '..' in p.parts:continue
  if not ('librocblas.so' in p.name or ('rocblas/library/' in a.name and a.isfile())):continue
  if '/opt/' not in '/'+a.name and not a.name.startswith('opt/'):continue
  selected.append({'name':a.name,'bytes':a.size,'link':a.linkname if a.issym() else None})
  if a.isfile():
   d=O.joinpath(*p.parts);d.parent.mkdir(parents=True,exist_ok=True)
   with t.extractfile(a) as src,d.open('wb') as dest:shutil.copyfileobj(src,dest)
(P/'selected-files.json').write_text(json.dumps({'image':repo,'layer':digest,'layer_size':n,'files':selected},indent=2));print('Selected',len(selected),'entries',sum(x['bytes'] for x in selected));print(json.dumps(selected[:10]))
