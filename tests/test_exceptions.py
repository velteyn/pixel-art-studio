"""Tests for pixel_studio.api.exceptions."""

from __future__ import annotations

import pytest

from pixel_studio.api.exceptions import BackendError, ConnectionError, TimeoutError


class TestBackendError:
    def test_message(self) -> None:
        err = BackendError("something broke")
        assert str(err) == "something broke"

    def test_status_code(self) -> None:
        err = BackendError("err", status_code=500)
        assert err.status_code == 500

    def test_no_status_code(self) -> None:
        err = BackendError("err")
        assert err.status_code is None

    def test_is_exception(self) -> None:
        assert issubclass(BackendError, Exception)

    def test_raise_catch(self) -> None:
        with pytest.raises(BackendError) as exc_info:
            raise BackendError("test", status_code=404)
        assert exc_info.value.status_code == 404


class TestConnectionError:
    def test_inherits_backend_error(self) -> None:
        assert issubclass(ConnectionError, BackendError)

    def test_catch_as_backend_error(self) -> None:
        with pytest.raises(BackendError):
            raise ConnectionError("conn failed")

    def test_message(self) -> None:
        err = ConnectionError("cannot reach host")
        assert str(err) == "cannot reach host"


class TestTimeoutError:
    def test_inherits_backend_error(self) -> None:
        assert issubclass(TimeoutError, BackendError)

    def test_catch_as_backend_error(self) -> None:
        with pytest.raises(BackendError):
            raise TimeoutError("timed out")

    def test_message(self) -> None:
        err = TimeoutError("request timed out")
        assert str(err) == "request timed out"
