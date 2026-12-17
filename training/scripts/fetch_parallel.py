"""Optional range fetcher for slow connections. Same pinned digest, no duplicate shard copies."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from fetch_base import DIR,REV,SPEC,verified,fetch,check
import json,requests,time,os,sys
lock=Lock()
def get_chunk(task):
    item,a,b=task
    name=item["rfilename"]
    part=DIR/(name+'.partial')
    ledger=DIR/(name+'.ranges')
    key=f'{a}-{b}'
    links=[f'https://huggingface.co/Qwen/Qwen3-1.7B/resolve/{REV}/', 'https://www.modelscope.cn/models/Qwen/Qwen3-1.7B/resolve/master/']
    done=0
    for retry in range(12):
        try:
            with requests.get(links[retry%len(links)]+name,headers={'Range':f'bytes={a+done}-{b-1}'},stream=True,timeout=(15,55)) as r:
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {a+done}-{b-1}/{item["size"]}':raise ValueError(f"range mismatch {r.status_code}")
                with part.open('r+b') as target:
                    target.seek(a+done)
                    for piece in r.iter_content(1024*256):
                        if done+len(piece)>b-a:raise ValueError('unexpected chunk size')
                        target.write(piece)
                        done+=len(piece)
                    target.flush()
                    os.fsync(target.fileno())
                if done==b-a:
                    with lock:
                        with ledger.open('a') as fd:print(key,file=fd)
                        print(time.strftime('%H:%M:%S'),name,key,'OK',flush=True)
                    return
        except (requests.RequestException,ValueError) as exc:
            print(time.strftime('%H:%M:%S'),'retry',name,key,retry,type(exc).__name__,flush=True)
            time.sleep(min(15,retry+2))
    raise RuntimeError('网络中断，使用此脚本续传 '+key)
def tasks(item):
    target=DIR/item['rfilename']
    if verified(target,item):return []
    if target.exists():raise ValueError('现有文件校验不符 '+target.name)
    if item['size']<128*1024**2:
        fetch(item);return []
    ledger=target.with_suffix(target.suffix+'.ranges')
    part=target.with_suffix(target.suffix+'.partial')
    if not ledger.exists():
        if not part.exists():part.touch()
        ledger.write_text(str(part.stat().st_size)+'\n')
    if not part.exists():raise ValueError('找不到分段文件')
    meta=ledger.read_text().strip().splitlines()
    begin=int(meta[0]);done=set(meta[1:]);chunks=[]
    if part.stat().st_size<begin:raise ValueError('下载进度错误')
    with part.open('r+b') as fp:fp.truncate(item['size'])
    for a in range(begin,item['size'],16*1024**2):
        b=min(item['size'],a+16*1024**2)
        if f'{a}-{b}' not in done:chunks.append((item,a,b))
    print(target.name,'prefix',begin,'todo',len(chunks),flush=True)
    return chunks
if __name__=='__main__':
    DIR.mkdir(parents=True,exist_ok=True)
    files=json.loads(SPEC.read_text(encoding='utf8'))['files']
    queue=[job for item in files for job in tasks(item)]
    with ThreadPoolExecutor(int(sys.argv[1]) if sys.argv[1:] else 6) as ex:list(ex.map(get_chunk,queue))
    for it in files:
        p=DIR/it['rfilename']
        if verified(p,it):continue
        part=p.with_suffix(p.suffix+'.partial')
        if not verified(part,it):raise ValueError('SHA-256 不符 '+p.name)
        os.replace(part,p)
        print('verified',p.name,flush=True)
    print('verified all',check()['revision'])

