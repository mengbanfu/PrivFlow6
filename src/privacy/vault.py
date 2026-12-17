"""本机可信域。SQLite 保存密文，Windows DPAPI 保护本用户的根密钥。"""

import ctypes
import hmac
import json
import os
import secrets
import time
from ctypes import wintypes as w
from datetime import UTC, datetime
from threading import RLock

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from settings import WORK, compact


def user_wrap(raw, unlock=False):
    class Blob(ctypes.Structure):
        _fields_ = [("size", w.DWORD), ("data", ctypes.c_void_p)]

    buf = ctypes.create_string_buffer(raw)
    src = Blob(len(raw), ctypes.addressof(buf))
    dest = Blob()
    lib = ctypes.windll.crypt32
    fn = lib.CryptUnprotectData if unlock else lib.CryptProtectData
    if not fn(ctypes.byref(src), None, None, None, None, 1, ctypes.byref(dest)):
        raise ctypes.WinError()
    try:
        return ctypes.string_at(dest.data, dest.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(dest.data))


def local_key():
    key = WORK / "local.dpapi"
    if not key.exists():
        with key.open("xb") as f:
            f.write(user_wrap(os.urandom(32)))
    return user_wrap(key.read_bytes(), True)


class Vault:
    """No direct agent access. Grants are minted only by the trusted controller."""

    def __init__(self, path=None, key=None):
        self.lock = RLock()
        root = key or (local_key() if path else os.urandom(32))
        self.cipher = AESGCM(hmac.digest(root, b"vault-v1", "sha256"))
        self.logkey = hmac.digest(root, b"audit-v1", "sha256")
        self.engine = create_engine(
            "sqlite:///" + str(path) if path else "sqlite://",
            connect_args={"check_same_thread": False},
            **({} if path else {"poolclass": StaticPool}),
        )
        with self.engine.begin() as c:
            c.execute(
                text(
                    "CREATE TABLE IF NOT EXISTS grants(id TEXT PRIMARY KEY,meta TEXT,blob BLOB, revoked INTEGER)"
                )
            )
            c.execute(
                text(
                    "CREATE TABLE IF NOT EXISTS audit(seq INTEGER PRIMARY KEY AUTOINCREMENT, payload TEXT, tag TEXT)"
                )
            )

    def mac(self, previous, data):
        return hmac.digest(self.logkey, (previous + data).encode(), "sha256").hex()

    def _append(self, c, event):
        payload = compact(dict(event, timestamp=datetime.now(UTC).isoformat()))
        prev = c.execute(text("SELECT tag FROM audit ORDER BY seq DESC LIMIT 1")).scalar() or ""
        c.execute(
            text("INSERT INTO audit(payload,tag) VALUES(:p,:t)"),
            {"p": payload, "t": self.mac(prev, payload)},
        )

    def message(self, task, source, receiver, channel, action, fields):
        with self.lock, self.engine.begin() as c:
            self._append(
                c,
                {
                    "task": task,
                    "op": "flow",
                    "actor": source,
                    "scope": receiver,
                    "channel": channel,
                    "action": action,
                    "fields": sorted(fields),
                },
            )

    def verify(self):
        prev = ""
        with self.lock, self.engine.connect() as c:
            for idx, (seq, payload, tag) in enumerate(
                c.execute(text("SELECT seq,payload,tag FROM audit ORDER BY seq")), 1
            ):
                if idx != seq or not hmac.compare_digest(self.mac(prev, payload), tag):
                    return False
                prev = tag
        return True

    def recent(self):
        with self.lock, self.engine.connect() as c:
            return [
                dict(json.loads(p), digest=h[:12], seq=i)
                for i, p, h in c.execute(
                    text("SELECT seq,payload,tag FROM audit ORDER BY seq DESC LIMIT 60")
                )
            ]

    def put(self, task, owner, receiver, purpose, source, value, ttl=600):
        if ttl <= 0 or ttl > 3600:
            raise ValueError("ttl")
        ref = secrets.token_hex(12)
        meta = compact(
            {
                "id": ref,
                "task": task,
                "owner": owner,
                "receiver": receiver,
                "purpose": purpose,
                "source": source,
                "expires": time.time() + ttl,
            }
        )
        nonce = os.urandom(12)
        blob = nonce + self.cipher.encrypt(nonce, compact(value).encode(), meta.encode())
        with self.lock, self.engine.begin() as c:
            c.execute(
                text("INSERT INTO grants VALUES(:id,:meta,:value,0)"),
                {"id": ref, "meta": meta, "value": blob},
            )
            self._append(
                c,
                {
                    "task": task,
                    "op": "write",
                    "ref": ref,
                    "actor": owner,
                    "scope": receiver,
                    "source": source,
                },
            )
        return ref

    def read(self, ref, task, actor, purpose):
        with self.lock, self.engine.begin() as c:
            row = c.execute(text("SELECT meta,blob,revoked FROM grants WHERE id=:i"), {"i": ref}).first()
            if row:
                metadata, blob, revoked = row
                m = json.loads(metadata)
                if (
                    not revoked
                    and m["id"] == ref
                    and m["task"] == task
                    and m["receiver"] == actor
                    and m["purpose"] == purpose
                    and m["expires"] > time.time()
                ):
                    value = json.loads(self.cipher.decrypt(blob[:12], blob[12:], metadata.encode()))
                    self._append(c, {"task": task, "op": "read", "ref": ref, "actor": actor})
                    return value
            self._append(c, {"task": task, "op": "deny", "ref": ref, "actor": actor})
        raise PermissionError("无访问权限或已失效")

    def revoke(self, ref, task):
        with self.lock, self.engine.begin() as c:
            meta = c.execute(text("SELECT meta FROM grants WHERE id=:r"), {"r": ref}).scalar()
            if not meta or json.loads(meta)["task"] != task:
                raise PermissionError("无访问权限")
            c.execute(text("UPDATE grants SET revoked=1,blob=x'' WHERE id=:r"), {"r": ref})
            self._append(c, {"task": task, "op": "revoke", "ref": ref, "actor": "controller"})

    def items(self):
        with self.lock, self.engine.connect() as c:
            return [
                dict(json.loads(m), revoked=bool(b), size=size)
                for m, b, size in c.execute(
                    text("SELECT meta,revoked,length(blob) FROM grants ORDER BY rowid DESC LIMIT 40")
                )
            ]
