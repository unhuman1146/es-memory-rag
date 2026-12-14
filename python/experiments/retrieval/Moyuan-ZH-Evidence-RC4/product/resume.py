"""Resolve the local benchmark by file path when prior run directories contain namesakes."""
from support import ROOT,LOG,read,save,sha,load_file
import sys,time
path=ROOT/'product/bench.py'
assert sha(path)==read(LOG/'protocol.json')['code']['bench.py']
sys.modules['bench']=load_file('bench',path)
src=ROOT/'product/source.py'
assert sha(src)==read(LOG/'protocol.json')['code']['source.py']
sys.modules['source']=load_file('source',src)
driver=load_file('corrected_external_split',ROOT/'product/continue_rc4.py')
if not (LOG/'resume.json').exists():
    save(LOG/'resume.json',{'utc':time.time(),'reason':'Explicit local module selection after an older benchmark shadowed the entry point.',
                           'entry_sha':sha(path),'driver_sha':sha(ROOT/'product/continue_rc4.py'),'rankings_committed':False})
driver.main()
