"""Explicitly fetch the pinned REALTALK text evaluation files, without images."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request,urlopen

REVISION='48b3ab884a34baf659243d3188df478dd401a70a'
FILES={
    'LICENSE':'e8f92e0e845063702a698af3ee4fa51297820d1dfe95102997b9aa371926228c',
    'README.md':'9bb7ca49fd1a4c0bef951e75b4b0c32e9f3e15f7cb112f084dddbf733b309a02',
    'data/Chat_10_Fahim_Muhhamed.json':'26135a9e3482f40bea4c71de570a2d994a361848111067e60587be1dd82a0127',
    'data/Chat_1_Emi_Elise.json':'4e947998a751a1ba2c3710fc873b90fbcbc234fda7a5e4e75db2b762e0f25a36',
    'data/Chat_2_Kevin_Elise.json':'4ac6e319c206731aa9a025c93325eb1edb43686cf39473f058c87ae7deb2d62a',
    'data/Chat_3_Kevin_Paola.json':'10c9208016538cbe7a28aafa6cfd72587b072677964c36ec242159fdf58961f2',
    'data/Chat_4_Emi_Paola.json':'80aa012ed6a918f5b317bd942b4d4811a158d27a6e07b7a5c6182994107a9367',
    'data/Chat_5_Nicolas_Nebraas.json':'32dd7c45786b1a26861dc1574a1bb698a855196fd2ae3fc0c091f3c9ab2d6d06',
    'data/Chat_6_Vanessa_Nicolas.json':'9d5ee072ab5a0667ef71d5644d7cd3a4c6777a1e6e2252bf306f310d982e40ac',
    'data/Chat_7_Nebraas_Vanessa.json':'b5716bb093217980e747dec0d98996829b569febc09587a025efc6b79806e9ce',
    'data/Chat_8_Akib_Muhhamed.json':'814f64ad7e8a46f0398f550fe84184e2ba495a292290b9ff96ffc95448280800',
    'data/Chat_9_Fahim_Akib.json':'05b9b4331bf0e25a2a64dc89c404622c83a61ab5e7c935fb7d844449caf6dd39',
}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);args=p.parse_args()
    target=args.root.resolve()/'data/realtalk'
    for name,expected in FILES.items():
        path=target/name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==expected:continue
        url=f'https://raw.githubusercontent.com/danny911kr/REALTALK/{REVISION}/{name}'
        with urlopen(Request(url,headers={'User-Agent':'Moyuan-evaluation'}),timeout=60) as response:data=response.read(8*1024*1024)
        if hashlib.sha256(data).hexdigest()!=expected:raise ValueError('pinned file hash mismatch: '+name)
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        print(name,flush=True)
    (target/'manifest.json').write_text(json.dumps({'revision':REVISION,'files':FILES},indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
