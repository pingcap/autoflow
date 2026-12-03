from typing import IO

from abc import ABC, abstractmethod


class FileStorage(ABC):
    @abstractmethod
    def open(self, name: str, mode: str = "rb") -> IO:
        raise NotImplementedError

    @abstractmethod
    def open_upload(self, name: str) -> IO:
        """Open a regular file beneath the upload directory for downloading."""
        raise NotImplementedError

    @abstractmethod
    def save(self, name: str, content: IO) -> None:
        raise NotImplementedError

    @abstractmethod
    def check_upload_for_erasure(self, name: str) -> None:
        """Verify the storage location before committing an upload retirement."""
        raise NotImplementedError

    @abstractmethod
    def delete(self, name: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def exists(self, name: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def size(self, name: str) -> int:
        raise NotImplementedError
