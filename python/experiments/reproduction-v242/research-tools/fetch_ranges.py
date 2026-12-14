"""Bounded resumable range downloads, verified against official HF LFS SHA256."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib,json,time,urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
JOBS=[('Qwen3-Embedding-0.6B','97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'),
      ('Qwen3-Reranker-0.6B','e61197ed45024b0ed8a2d74b80b4d909f1255473')]
CHUNK=8*1024*1024

def part(job):
    name,rev,file,start,end,total,path=job
    if path.exists() and path.stat().st_size==end-start+1:return path
    for attempt in range(6):
        try:
            url=f'https://huggingface.co/Qwen/{name}/resolve/{rev}/{file}?download=true&part={start}'
            rq=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
            with urllib.request.urlopen(rq,timeout=45) as response:
                if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{total}':
                    raise ValueError('server did not honor exact range')
                data=response.read(end-start+2)
            if len(data)!=end-start+1:raise ValueError('incomplete chunk')
            path.write_bytes(data)
            return path
        except Exception as exc:
            if attempt==5:raise
            time.sleep(min(2**attempt,16))

def main():
    all_jobs=[]; files=[]
    for name,rev in JOBS:
        with urllib.request.urlopen(f'https://huggingface.co/api/models/Qwen/{name}/tree/{rev}',timeout=30) as r:tree=json.load(r)
        for row in tree:
            file=row['path']
            if row['type']!='file' or not file.endswith(('.json','.txt','.safetensors','.jinja','.md')):continue
            target=ROOT/'models'/name/file
            if target.exists() and target.stat().st_size==row['size']:
                if not row.get('lfs') or hashlib.sha256(target.read_bytes()).hexdigest()==row['lfs']['oid']:continue
            folder=ROOT/'parts'/name/file;folder.mkdir(parents=True,exist_ok=True)
            jobs=[(name,rev,file,i,min(row['size']-1,i+CHUNK-1),row['size'],folder/f'{i}.part')
                  for i in range(0,row['size'],CHUNK)]
            all_jobs.extend(jobs);files.append((target,row,jobs))
    print(json.dumps({'chunks':len(all_jobs),'bytes':sum(j[4]-j[3]+1 for j in all_jobs)}),flush=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        for i,future in enumerate(as_completed([pool.submit(part,j) for j in all_jobs]),1):
            future.result()
            if i%10==0:print(f'finished chunks {i}/{len(all_jobs)}',flush=True)
    for target,row,jobs in files:
        sha=hashlib.sha256()
        with target.open('wb') as out:
            for job in jobs:
                data=job[-1].read_bytes();out.write(data);sha.update(data)
        assert target.stat().st_size==row['size']
        if row.get('lfs'):assert sha.hexdigest()==row['lfs']['oid']
        print(json.dumps({'file':str(target),'sha256':sha.hexdigest(),'lfs_verified':bool(row.get('lfs'))}),flush=True)
    for name,rev in JOBS:
        target=ROOT/'models'/name
        entries={}
        for p in target.rglob('*'):
            if p.is_file() and '.cache' not in p.parts and p.name!='asset-manifest.json':
                digest=hashlib.sha256()
                with p.open('rb') as handle:
                    for data in iter(lambda:handle.read(CHUNK),b''):digest.update(data)
                entries[p.relative_to(target).as_posix()]={'bytes':p.stat().st_size,'sha256':digest.hexdigest()}
        (target/'asset-manifest.json').write_text(json.dumps({'repo':'Qwen/'+name,'revision':rev,'files':entries},indent=2),encoding='utf-8')

if __name__=='__main__':main()
