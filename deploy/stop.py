"""Signal this copy's launcher using its local random instance token. Never kills by process name or port."""
import json,re,time,socket
from pathlib import Path
WORK=Path(__file__).resolve().parents[1]/'work'
def open_now(port):
    with socket.socket() as s:
        s.settimeout(.35)
        return s.connect_ex(('127.0.0.1',port))==0
def stop():
    live=WORK/'web-run.json'
    if not live.is_file():
        print('本项目没有已登记的运行实例。')
        return
    state=json.loads(live.read_text(encoding='utf8'))
    token=state.get('token','')
    if not re.fullmatch('[0-9a-f]{24}',token) or state.get('port')!=18963:
        raise SystemExit('登记项损坏，未处理任何进程。')
    marker=WORK/('stop-'+token)
    marker.touch(exist_ok=True)
    print('已发送本地停止请求。当前推理会先执行完。',flush=True)
    for _ in range(450):
        if not live.exists() and not any(open_now(p) for p in [18963,18964,18965,18966]):
            print('工作台和本项目的模型服务均已停止。')
            return
        if live.is_file() and not open_now(18963):
            import ctypes
            proc=ctypes.windll.kernel32.OpenProcess(0x1000,False,state.get('pid',0))
            if proc:ctypes.windll.kernel32.CloseHandle(proc)
            else:
                print('没有在运行的已登记实例。保留旧登记，下一次启动会写入新令牌。')
                return
        time.sleep(.4)
    raise SystemExit('停止请求已发出，服务尚未完全退出。请检查是否仍有在途任务或其他进程占用端口。')
if __name__=='__main__':stop()
