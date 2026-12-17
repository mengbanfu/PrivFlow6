"""Only fetch official files. Verify pinned Git objects and LFS payloads before activation."""
import concurrent.futures, hashlib, json, os, time
from pathlib import Path
import requests
REV="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
ROOT=Path(__file__).resolve().parents[1]
DIR=ROOT/'base'/'Qwen3-1.7B'
SPEC=ROOT/'configs'/'qwen3_files.json'
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def verified(file,item):
    if not file.exists() or file.stat().st_size!=item['size']:return False
    if 'lfs' in item:return digest(file)==item['lfs']['sha256']
    return hashlib.sha1(f"blob {item['size']}\0".encode()+file.read_bytes()).hexdigest()==item['blobId']
def fetch(item):
    name=item['rfilename']
    if Path(name).name!=name or '..' in name:raise ValueError(name)
    path=DIR/name
    if verified(path,item):return
    if path.exists():raise ValueError('已存在文件校验失败，拒绝覆盖 '+name)
    part=DIR/(name+'.partial')
    for attempt in range(16):
        start=part.stat().st_size if part.exists() else 0
        if start==item['size']:break
        mirrors=[f'https://huggingface.co/Qwen/Qwen3-1.7B/resolve/{REV}/', 'https://www.modelscope.cn/models/Qwen/Qwen3-1.7B/resolve/master/',f'https://hf-mirror.com/Qwen/Qwen3-1.7B/resolve/{REV}/']
        url=mirrors[attempt%3]+name
        try:
            with requests.get(url,stream=True,headers={'Range':f'bytes={start}-'} if start else {},timeout=(16,70)) as response:
                response.raise_for_status()
                if start and not (response.status_code==206 and response.headers.get('Content-Range','').startswith(f'bytes {start}-')):raise ValueError('no valid resume')
                print('receiving',name,start,url.split('/')[2],flush=True)
                with part.open('ab') as fp:
                    last=start
                    for block in response.iter_content(1024*1024):
                        if fp.tell()+len(block)>item['size']: raise ValueError('too large')
                        fp.write(block)
                        if fp.tell()-last>=100*1024*1024:print(name,fp.tell(),'/',item['size'],flush=True);last=fp.tell()
        except (requests.RequestException,ValueError) as e:
            print('retry',name,attempt,type(e).__name__,str(getattr(e,'response',''))[:24],flush=True)
            time.sleep(2)
    if not verified(part,item):raise RuntimeError('incomplete or wrong checksum '+name)
    os.replace(part,path)
    print('verified',name,flush=True)
def check():
    spec=json.loads(SPEC.read_text(encoding='utf8'))
    assert spec['revision']==REV and len(spec['files'])>=10
    for it in spec['files']:
        if not verified(DIR/it['rfilename'],it): raise RuntimeError('模型校验失败 '+it['rfilename'])
    return spec
if __name__=='__main__':
    DIR.mkdir(parents=True,exist_ok=True)
    if not SPEC.exists():
        r=requests.get('https://huggingface.co/api/models/Qwen/Qwen3-1.7B?blobs=true',timeout=30)
        r.raise_for_status();data=r.json()
        if data['sha']!=REV:raise RuntimeError('请使用已固定的版本清单')
        SPEC.write_text(json.dumps(dict(repo='Qwen/Qwen3-1.7B',revision=REV,license=data['cardData']['license'],files=[i for i in data['siblings'] if not i['rfilename'].startswith('.')]),indent=2),encoding='utf8')
    items=json.loads(SPEC.read_text(encoding='utf8'))['files']
    with concurrent.futures.ThreadPoolExecutor(5) as pool:list(pool.map(fetch,items))
    print('all files verified',check()['revision'])

