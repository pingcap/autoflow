import errno
import os
from pathlib import Path
import shutil
import stat
import tempfile
from contextlib import contextmanager, ExitStack
from typing import IO

from app.file_storage.base import FileStorage
from app.core.config import settings


class LocalFileStorage(FileStorage):
    def path(self, name: str) -> str:
        root = Path(settings.LOCAL_FILE_STORAGE_PATH).resolve()
        path = (root / name).resolve()
        if Path(name).is_absolute() or path == root or not path.is_relative_to(root):
            raise ValueError("Invalid storage path")
        return str(path)

    def open(self, name: str, mode: str = "rb") -> IO:
        return open(self.path(name), mode)

    @contextmanager
    def _upload_parent(self, name: str):
        parts = name.split("/")
        if (
            len(parts) < 2
            or parts[0] != "uploads"
            or any(part in {"", ".", ".."} for part in parts)
        ):
            raise ValueError("Invalid upload path")

        # Open relative to directory descriptors so a renamed directory or a
        # symlink cannot change which tree the open file belongs to.
        directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        with ExitStack() as directories:
            directory = os.open(
                settings.LOCAL_FILE_STORAGE_PATH, os.O_RDONLY | os.O_DIRECTORY
            )
            directories.callback(os.close, directory)
            try:
                for component in parts[:-1]:
                    directory = os.open(component, directory_flags, dir_fd=directory)
                    directories.callback(os.close, directory)
                yield directory, parts[-1]
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise ValueError("Invalid upload path") from exc
                raise

    def open_upload(self, name: str) -> IO:
        with self._upload_parent(name) as (directory, leaf):
            fd = os.open(
                leaf,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                dir_fd=directory,
            )
        with ExitStack() as opened:
            opened.callback(os.close, fd)
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("Invalid upload file")
            file = os.fdopen(fd, "rb")
            opened.pop_all()
            return file

    def save(self, name: str, content: IO) -> None:
        path = self.path(name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with tempfile.TemporaryDirectory(dir=os.path.dirname(path)) as directory:
            staged = os.path.join(directory, "upload")
            with open(staged, "wb") as destination:
                shutil.copyfileobj(content, destination, length=64 * 1024)
            os.replace(staged, path)

    def _erasable_file(self, directory: int, leaf: str) -> bool:
        try:
            metadata = os.stat(leaf, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            return False
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise ValueError("Invalid upload file")
        return True

    def check_upload_for_erasure(self, name: str) -> None:
        with self._upload_parent(name) as (directory, leaf):
            self._erasable_file(directory, leaf)

    def delete(self, name: str) -> None:
        with self._upload_parent(name) as (directory, leaf):
            if self._erasable_file(directory, leaf):
                os.unlink(leaf, dir_fd=directory)

    def exists(self, name: str) -> bool:
        return os.path.exists(self.path(name))

    def size(self, name: str) -> int:
        return os.path.getsize(self.path(name))
