"""Check the delivered kit, record replay completeness, and reclaim the RC7 scratch directory."""
import csv,base64,hashlib,io,json,shutil,stat,sys,zipfile
from pathlib import Path
root=Path(__file__).resolve().parents[1];log=root/'logs'
def read(p):return json.loads(p.read_text('utf8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    manifest=root/'SHA256SUMS.json'
    if sys.argv[1]=='clean':
        assert read(log/'service.json')['offline_installed'] and read(log/'audit.json')['count']==len(read(log/'split.json')['ids'])
        target=root/'scratch';assert target.resolve(strict=True)==Path('E:/Moyuan-ZH-Order-RC7/scratch') and target.parent.resolve()==root
        tree=[target,*target.rglob('*')]
        assert not any(p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT for p in tree)
        size=sum(p.stat().st_size for p in tree if p.is_file())
        shutil.rmtree(target);assert not target.exists()
        (log/'cleanup.json').write_text(json.dumps({'bytes_removed':size,'scratch_absent':True,'public_corpora_streamed':True}),encoding='utf8')
        return
    assert not (root/'scratch').exists() and read(log/'cleanup.json')['scratch_absent']
    kit,=(root/'product').glob('*.zip')
    assert sha(kit)==read(log/'decision.json')['package_sha256']==read(log/'package.json')['zip']
    with zipfile.ZipFile(kit) as z:
        assert z.testzip() is None;wheels=[n for n in z.namelist() if n.endswith('.whl')];assert len(wheels)==10
        parent,=(root.parent/'Moyuan-ZH-Recall-RC6'/'product').glob('*.zip')
        assert sha(parent)==read(log/'package.json')['base_kit']
        with zipfile.ZipFile(parent) as previous:
            old=[n for n in previous.namelist() if n.endswith('.whl')]
            assert len(old)==9 and all(previous.read(n)==z.read(n) for n in old)
        for wheel in wheels:
            with zipfile.ZipFile(io.BytesIO(z.read(wheel))) as w:
                record,=[n for n in w.namelist() if n.endswith('.dist-info/RECORD')]
                for name,h,sz in csv.reader(io.StringIO(w.read(record).decode())):
                    if name==record and not h:continue
                    blob=w.read(name);kind,expected=h.split('=',1)
                    assert kind=='sha256' and len(blob)==int(sz) and base64.urlsafe_b64encode(hashlib.sha256(blob).digest()).decode().rstrip('=')==expected
                if wheel.startswith('moyuan_order_memory-'):
                    assert w.read('moyuan_order_memory.py')==(root/'product/moyuan_order_memory.py').read_bytes()
    from reader_export7 import verify_sources
    verify_sources(root,read(log/'ready.json'))
    assert sha(log/'rankings.gz')==read(log/'committed.json')['sha']
    text=(root/'逐题复盘.md').read_text('utf8');assert text.count('### ')==50 and text.count('**证据 ')==55
    sums={p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*')) if p.is_file() and p!=manifest}
    with manifest.open('x',encoding='utf8') as fp:json.dump(sums,fp,ensure_ascii=False,indent=2)
    assert all(sha(root/p)==v for p,v in read(manifest).items())
    print('verified',len(sums),'files,',sum(p.stat().st_size for p in root.rglob('*') if p.is_file()),'bytes; global lower bound',read(log/'storage-after.json')['lower_bound'])
if __name__=='__main__':main()

