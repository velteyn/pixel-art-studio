from __future__ import annotations


class BackendError(Exception):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ConnectionError(BackendError):
    pass


class TimeoutError(BackendError):
    pass
