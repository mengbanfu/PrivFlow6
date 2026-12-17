"""Optional offline wheel-payload reuse on this Windows host. Never touches source files."""
import io,zipfile,requests,csv,hashlib,base64,sys,json,shutil,os,time
from importlib.metadata import distribution
from pathlib import Path
T=Path(__file__).resolve().parents[1]
D=T.parent/'.venv/Lib/site-packages'
URL='https://download.pytorch.org/whl/cu124/torch-2.5.1%2Bcu124-cp311-cp311-win_amd64.whl'
SIZE=2510750521
META='torch-2.5.1+cu124.dist-info'
class PartialWheel(io.RawIOBase):
    def __init__(self):self.at=0;self.lo=SIZE-3*1024**2;self.buf=self.pull(self.lo,SIZE)
    def pull(self,lo,hi):
        r=requests.get(URL,headers={'Range':f'bytes={lo}-{hi-1}'},timeout=(18,80))
        if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {lo}-{hi-1}/{SIZE}':raise IOError('wheel range')
        return r.content
    def seekable(self):return True
    def tell(self):return self.at
    def seek(self,at,whence=0):
        self.at=[0,self.at,SIZE][whence]+at
        if self.at<0:raise OSError()
        return self.at
    def read(self,n=-1):
        start=self.at;stop=SIZE if n<0 else min(SIZE,start+n)
        if stop<=start:return b''
        self.at=stop
        return self.buf[start-self.lo:stop-self.lo] if start>=self.lo else self.pull(start,stop)
def verify_copy(install):
    d=distribution('torch')
    if d.version!='2.5.1+cu124':raise ValueError('安装源必须是 PyTorch 2.5.1+cu124')
    cache=T/'logs/torch.upstream.RECORD'
    if not cache.exists():
        with zipfile.ZipFile(PartialWheel()) as z:record=z.read(META+'/RECORD')
        cache.write_bytes(record)
    else:record=cache.read_bytes()
    count=total=0
    src=Path(d.locate_file('')).resolve()
    if T.parent in src.parents:raise ValueError('不能从当前虚拟环境导入')
    if install and (D/'torch').exists():raise FileExistsError("目标已存在，不覆盖")
    for name,hh,n in csv.reader(record.decode().splitlines()):
        rel=Path(name)
        if rel.parts[0] not in ('torch','torchgen','functorch',META) or '..' in rel.parts:raise ValueError(name)
        if not hh:
            if name!=META+'/RECORD':raise ValueError(name)
            continue
        f=src/rel
        if not f.resolve().is_relative_to(src) or f.stat().st_size!=int(n):raise ValueError(name)
        h=hashlib.sha256()
        out=None
        if install:
            dest=D/rel
            dest.parent.mkdir(exist_ok=True,parents=True)
            out=dest.open('xb')
        try:
            with f.open('rb') as x:
                while b:=x.read(1024**2):
                    h.update(b)
                    if out:out.write(b)
        finally:
            if out:out.close()
        if hh!='sha256='+base64.urlsafe_b64encode(h.digest()).decode().rstrip('='):raise ValueError(name)
        count+=1;total+=int(n)
        if count%2000==0:print('verified',count,total,flush=True)
    if install:(D/META/'RECORD').write_bytes(record)
    msg=dict(verified=count,bytes=total,version=d.version,file_source='system Torch wheel payload verified file by file against upstream RECORD',
             record_sha256=hashlib.sha256(record).hexdigest(),url=URL,installed=install,checked=time.time())
    (T/'logs'/('torch_payload_install.json' if install else 'torch_payload_check.json')).write_text(json.dumps(msg,indent=2),encoding='utf8')
    print(msg)
if __name__=='__main__':verify_copy('--install' in sys.argv)

