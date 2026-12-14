"""Build a pure-Python add-on wheel without staging another copy of the host."""
import base64
import csv
import hashlib
import io
import zipfile
from pathlib import Path
from experiment_common import ROOT,LOG,read,write,sha
def build():
    assert read(LOG/'service.json')['two_proofs_and_receipts']
    name='moyuan_kag_preview';version='0.1.0'
    dist=f'{name}-{version}.dist-info'
    wheel=ROOT/'product'/f'{name}-{version}-py3-none-any.whl'
    if wheel.exists():raise FileExistsError(wheel)
    payload={p:(ROOT/'product'/p).read_bytes() for p in ('moyuan_kag_preview.py','moyuan_kag_learned.py')}
    payload[dist+'/METADATA']=('Metadata-Version: 2.1\nName: moyuan-kag-preview\nVersion: 0.1.0\n'
        'Requires-Python: >=3.11\nRequires-Dist: moyuan-memory==2.4.7\n'
        'Summary: Optional source-linked two-hop retrieval for Moyuan\n\nLocal experimental add-on.\n').encode()
    payload[dist+'/WHEEL']=b'Wheel-Version: 1.0\nGenerator: moyuan-local\nRoot-Is-Purelib: true\nTag: py3-none-any\n'
    buf=io.StringIO(newline='');writer=csv.writer(buf)
    for f,data in payload.items():
        encoded=base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
        writer.writerow((f,'sha256='+encoded,len(data)))
    writer.writerow((dist+'/RECORD','',''));payload[dist+'/RECORD']=buf.getvalue().encode()
    with zipfile.ZipFile(wheel,'x',zipfile.ZIP_DEFLATED) as z:
        for f,data in payload.items():z.writestr(f,data)
    with zipfile.ZipFile(wheel) as z:
        assert z.testzip() is None and all(z.read(f)==data for f,data in payload.items())
    print(wheel.name,sha(wheel))
if __name__=='__main__':build()

