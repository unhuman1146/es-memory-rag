"""Check the delivered kit, record replay completeness, and reclaim the RC8 scratch directory."""
import csv,base64,hashlib,io,json,shutil,stat,sys,zipfile
from pathlib import Path
root=Path(__file__).resolve().parents[1];log=root/'logs'
def read(p):return json.loads(p.read_text('utf8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    manifest=root/'SHA256SUMS.json'
    if sys.argv[1]=='clean':
        assert read(log/'service.json')['offline_installed'] and read(log/'audit.json')['n']==len(read(log/'split.json')['ids'])
        target=root/'scratch';assert target.resolve(strict=True)==Path('E:/Moyuan-ZH-Conditional-RC8/scratch') and target.parent.resolve()==root
        tree=[target,*target.rglob('*')]
        assert not any(p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT for p in tree)
        size=sum(p.stat().st_size for p in tree if p.is_file())
        shutil.rmtree(target);assert not target.exists()
        (log/'cleanup.json').write_text(json.dumps({'bytes_removed':size,'scratch_absent':True,'public_corpora_streamed':True}),encoding='utf8')
        return
    assert not (root/'scratch').exists() and read(log/'cleanup.json')['scratch_absent']
    kit,=(root/'product').glob('*.zip')
    assert sha(kit)==read(log/'decision.json')['kit']==read(log/'package.json')['zip']
    with zipfile.ZipFile(kit) as z:
        assert z.testzip() is None;wheels=[n for n in z.namelist() if n.endswith('.whl')];assert len(wheels)==11
        parent,=(root.parent/'Moyuan-ZH-Order-RC7'/'product').glob('*.zip')
        assert sha(parent)==read(log/'package.json')['base_kit']
        with zipfile.ZipFile(parent) as previous:
            old=[n for n in previous.namelist() if n.endswith('.whl')]
            assert len(old)==10 and all(previous.read(n)==z.read(n) for n in old)
        for wheel in wheels:
            with zipfile.ZipFile(io.BytesIO(z.read(wheel))) as w:
                record,=[n for n in w.namelist() if n.endswith('.dist-info/RECORD')]
                for name,h,sz in csv.reader(io.StringIO(w.read(record).decode())):
                    if name==record and not h:continue
                    blob=w.read(name);kind,expected=h.split('=',1)
                    assert kind=='sha256' and len(blob)==int(sz) and base64.urlsafe_b64encode(hashlib.sha256(blob).digest()).decode().rstrip('=')==expected
                if wheel.startswith('moyuan_conditional_memory-'):
                    assert w.read('moyuan_conditional_memory.py')==(root/'product/moyuan_conditional_memory.py').read_bytes()
    assert all(sha(root/'product'/k)==v for k,v in read(log/'ready.json')['code'].items())
    assert sha(log/'rankings.gz')==read(log/'committed.json')['sha']
    assert len(read(log/'case-views.json'))==3 and len(read(log/'guards.json'))==15 and (root/'实验报告.md').stat().st_size>2000
    sums={p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*')) if p.is_file() and p!=manifest}
    with manifest.open('x',encoding='utf8') as fp:json.dump(sums,fp,ensure_ascii=False,indent=2)
    assert all(sha(root/p)==v for p,v in read(manifest).items())
    print('verified',len(sums),'files,',sum(p.stat().st_size for p in root.rglob('*') if p.is_file()),'bytes; global lower bound',read(log/'storage-after.json')['lower_bound'])
if __name__=='__main__':main()
