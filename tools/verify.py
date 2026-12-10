"""Verify the published source/data manifest; never imports HIP or runs a model."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def main():
    m=json.loads((ROOT/'MANIFEST.json').read_text(encoding='utf-8'));bad=[]
    for row in m['files']:
        p=ROOT/row['path']
        if not p.is_file() or p.stat().st_size!=row['bytes'] or hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:
            bad.append(row['path'])
    print(json.dumps({'checked':len(m['files']),'mismatch':bad,'gpu_started':False},indent=2))
    if bad:raise SystemExit(1)
if __name__=='__main__':main()
