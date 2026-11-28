"""OS-released local ownership: one GPU inference backend per configured lock path."""
import fcntl
from pathlib import Path

from inspection.artifacts import lock_path


class BackendLease:
    def __init__(self,path=None):
        self.path=Path(path) if path is not None else lock_path()
        self.handle=None

    def acquire(self):
        if self.handle is not None:raise RuntimeError('Backend lease already held by this owner')
        self.path.parent.mkdir(parents=True,exist_ok=True)
        handle=self.path.open('a')
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:
            handle.close()
            raise RuntimeError('Another Task 010 backend owns the local inference lease; stop it before starting another port') from error
        self.handle=handle
        return self

    def close(self):
        if self.handle is not None:
            fcntl.flock(self.handle,fcntl.LOCK_UN);self.handle.close();self.handle=None

    def __enter__(self):return self.acquire()
    def __exit__(self,*_):self.close()
