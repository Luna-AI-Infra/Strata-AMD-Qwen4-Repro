import urllib.request,json,gzip,hashlib,tarfile,io,concurrent.futures
from pathlib import Path,PurePosixPath
P=Path(__file__).resolve().parents[1]/'dependencies/cache';P.mkdir(parents=True,exist_ok=True);root='https://repo.radeon.com/rocm/apt/6.1.2/';s=gzip.decompress(urllib.request.urlopen(root+'dists/jammy/main/binary-amd64/Packages.gz',timeout=20).read()).decode();meta=[]
for b in s.split('\n\n'):
 d=dict(x.split(': ',1) for x in b.splitlines() if ': ' in x and not x.startswith(' '))
 if d.get('Package') in ['hipblas','rocblas','rocsolver','rocsparse']:meta.append({k:d[k] for k in ['Package','Version','Filename','Size','SHA256']})
(P/'official-6.1.2-packages.json').write_text(json.dumps(meta,indent=2))
def fetch(d):
 raw=urllib.request.urlopen(root+d['Filename'],timeout=60).read();assert len(raw)==int(d['Size']) and hashlib.sha256(raw).hexdigest()==d['SHA256'];(P/(d['Package']+'.deb')).write_bytes(raw);return d['Package'],raw
links=[];O=P/'matched-libs';O.mkdir(exist_ok=True)
with concurrent.futures.ThreadPoolExecutor(4) as pool:
 for name,raw in pool.map(fetch,meta):
  assert raw[:8]==b'!<arch>\n';i=8
  while i<len(raw):
   h=raw[i:i+60];size=int(h[48:58]);member=h[:16].decode().strip().rstrip('/');body=raw[i+60:i+60+size];i+=60+size+(size%2)
   if not member.startswith('data.tar'):continue
   with tarfile.open(fileobj=io.BytesIO(body),mode='r:*') as t:
    for a in t:
     x=a.name.lstrip('./');pre='opt/rocm-6.1.2/lib/'
     if not x.startswith(pre):continue
     rel=x[len(pre):];p=PurePosixPath(rel)
     if p.is_absolute() or '..' in p.parts:continue
     if a.issym():links.append({'name':'lib/'+rel,'target':a.linkname})
     elif a.isfile():
      dest=O.joinpath(*p.parts);dest.parent.mkdir(parents=True,exist_ok=True)
      with t.extractfile(a) as z,dest.open('wb') as f:
       while True:
        q=z.read(4<<20)
        if not q:break
        f.write(q)
  print('Verified and extracted',name,flush=True)
# Add gfx803-specific data to the matched official rocBLAS 6.1.2 library, retaining official generic data.
C=P/'extracted/opt/rocm-6.1.2/lib/rocblas/library';import shutil
for x in C.iterdir():
 if x.is_file() and x.stat().st_size and not x.name.startswith('.wh.'):
  dest=O/'rocblas/library'/x.name
  if 'gfx803' in x.name or not dest.exists():shutil.copy2(x,dest)
f=P/'matched-6.1.2-gfx803-libs.tar.gz'
with tarfile.open(f,'w:gz',compresslevel=3) as t:
 for x in O.rglob('*'):
  if x.is_file():t.add(x,arcname='lib/'+x.relative_to(O).as_posix(),recursive=False)
 for x in links:
  p=PurePosixPath(x['target'])
  if p.is_absolute() or '..' in p.parts:continue
  a=tarfile.TarInfo(x['name']);a.type=tarfile.SYMTYPE;a.linkname=x['target'];t.addfile(a)
print('Matched isolated bundle',f.stat().st_size,flush=True)
