"""Prove the answer-generating process is running on the selected Aliyun ECS."""
import json
import urllib.request
from pathlib import Path


def require_ecs(expected_instance=None):
    host = "http://100.100.100.200/latest/"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        request = urllib.request.Request(host + "api/token", method="PUT",
            headers={"X-aliyun-ecs-metadata-token-ttl-seconds": "60"})
        with opener.open(request, timeout=3) as response:
            token = response.read(4096).decode("utf-8")
        values = {}
        for name in ("instance-id", "region-id"):
            request = urllib.request.Request(host + "meta-data/" + name,
                headers={"X-aliyun-ecs-metadata-token": token})
            with opener.open(request, timeout=3) as response:
                values[name] = response.read(4096).decode("utf-8").strip()
    except Exception:
        raise RuntimeError("Cloud execution required: Aliyun ECS IMDSv2 is unavailable. No model call was made.") from None
    if not values["instance-id"].startswith("i-") or values["region-id"] != "cn-beijing":
        raise RuntimeError("Expected an Aliyun ECS instance in cn-beijing.")
    if expected_instance and values["instance-id"] != expected_instance:
        raise RuntimeError("The ECS instance does not match the task resource manifest.")
    return values


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


class RunLock:
    """OS-released lock: a killed run cannot leave a stale lock blocking resume."""
    def __init__(self, path):
        self.path = Path(path)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+b")
        import os
        try:
            if os.name == "nt":
                import msvcrt
                self.handle.seek(0)
                if not self.handle.read(1):
                    self.handle.write(b"0")
                    self.handle.flush()
                self.handle.seek(0)
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.handle.close()
            raise RuntimeError("Another process is already using this output directory.") from None
        return self

    def __exit__(self, *args):
        self.handle.close()
