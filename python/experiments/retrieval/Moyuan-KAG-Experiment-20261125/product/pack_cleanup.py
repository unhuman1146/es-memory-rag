"""Keep only the tested add-on, reproducibility scripts, experiment report and logs."""
from pathlib import Path
from collections import Counter
import json
import os
import shutil
import ctypes
from experiment_common import ROOT,LOG,TMP,read,write,sha
def usage(folder):
    get=ctypes.windll.kernel32.GetCompressedFileSizeW
    get.argtypes=[ctypes.c_wchar_p,ctypes.POINTER(ctypes.c_ulong)];get.restype=ctypes.c_ulong
    total=allocated=count=0
    for parent,dirs,files in os.walk(folder):
        for n in files:
            p=Path(parent)/n
            try:
                st=p.stat()
            except FileNotFoundError:continue
            total+=st.st_size;count+=1
            high=ctypes.c_ulong();low=get(str(p),ctypes.byref(high))
            if low!=0xffffffff:allocated+=(high.value<<32)+low
    return {'bytes':total,'allocated_file_bytes':allocated,'files':count}
def main():
    assert ROOT.resolve()==Path('E:/Moyuan-KAG-Experiment-20261125').resolve() and ROOT.drive.upper()=='E:'
    assert TMP.resolve().parent==ROOT.resolve() and TMP.name=='scratch' and not TMP.is_symlink()
    assert all(not (p.stat(follow_symlinks=False).st_file_attributes & 1024) for p in TMP.rglob('*')), 'unexpected scratch reparse point'
    assert read(LOG/'independent-audit.json')['metrics_and_p95_match']
    assert read(LOG/'wheel-validation.json')['passed']
    assert read(LOG/'service.json')['learned_fallback']
    assert (ROOT/'实验报告.md').is_file() and read(LOG/'provider-final.json')['status']
    # Retain the provider's actual refusal without copying prompts, local databases, or sessions.
    lines=[]
    for p in (TMP/'opencode').glob('XDG_DATA_HOME/opencode/log/*.log'):
        for line in p.read_text(encoding='utf-8',errors='replace').splitlines():
            if 'Free usage limit reached' in line and 'hy4-flash-free' in line:
                lines.append({'timestamp':line.split(' ',1)[0].removeprefix('timestamp='),
                              'error_text':line.split('AI_APICallError: ',1)[-1].split('"',1)[0][:380]})
    write(LOG/'provider-evidence.json',{'provider':'opencode','model':'hy4-flash-free','official_log_lines':lines})
    before=usage(ROOT);scratch=usage(TMP)
    shutil.rmtree(TMP)
    assert not TMP.exists()
    write(LOG/'cleanup.json',{'before_cleanup':before,'removed_scratch':scratch,'after_removal_before_manifests':usage(ROOT),
        'scratch_absent':True,'temp_allowance_bytes':50_000_000_000,'retained':'product, logs, report and checksums'})
    manifest={p.relative_to(ROOT).as_posix():sha(p) for p in ROOT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.json'}
    write(ROOT/'SHA256SUMS.json',manifest)
    assert all(sha(ROOT/f)==h for f,h in read(ROOT/'SHA256SUMS.json').items())
    print(json.dumps({'final':usage(ROOT),'checksums_verified':len(manifest)}))
if __name__=='__main__':main()

