# SPDX-License-Identifier: GPL-3.0-or-later
import asyncio
import random
import time
from collections.abc import AsyncGenerator
from email.utils import formatdate
from pathlib import Path
from typing import Any
from unittest import mock
from unittest.mock import MagicMock

import aiohttp
import aiohttp_retry
import pytest
import requests
from requests.adapters import HTTPAdapter
from requests.auth import AuthBase, HTTPBasicAuth

from hermeto.core.config import get_config
from hermeto.core.errors import FetchError
from hermeto.core.package_managers import general
from hermeto.core.package_managers.general import (
    RetryAfterJitterRetry,
    _async_download_binary_file,
    _get_pkg_requests_session,
    async_download_files,
    download_binary_file,
)
from tests.common_utils import GIT_REF


@pytest.mark.parametrize("auth", [None, HTTPBasicAuth("user", "password")])
@pytest.mark.parametrize("insecure", [True, False])
@pytest.mark.parametrize("chunk_size", [1024, 2048])
def test_download_binary_file(
    auth: AuthBase | None, insecure: bool, chunk_size: int, tmp_path: Path
) -> None:
    config = get_config()
    timeout = (config.http.connect_timeout, config.http.read_timeout)
    url = "http://example.org/example.tar.gz"
    content = b"file content"

    mock_session = mock.MagicMock()
    mock_response = mock_session.get.return_value.__enter__.return_value
    mock_response.raise_for_status.return_value = None
    mock_response.iter_content.return_value = [content]

    with mock.patch(
        "hermeto.core.package_managers.general._get_pkg_requests_session",
        return_value=mock_session,
    ):
        download_path = tmp_path.joinpath("example.tar.gz")
        download_binary_file(
            url, str(download_path), auth=auth, insecure=insecure, chunk_size=chunk_size
        )

    assert download_path.read_bytes() == content
    mock_session.get.assert_called_once_with(
        url, stream=True, verify=not insecure, auth=auth, timeout=timeout
    )
    mock_response.iter_content.assert_called_with(chunk_size=chunk_size)


@mock.patch("hermeto.core.package_managers.general._get_pkg_requests_session")
def test_download_binary_file_failed(mock_get_pkg_requests_session: MagicMock) -> None:
    mock_get_pkg_requests_session.return_value.get.side_effect = requests.RequestException()
    with pytest.raises(FetchError):
        download_binary_file("http://example.org/example.tar.gz", "/example.tar.gz")


def test_max_retries_propagated_to_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that max_retries config value is propagated to the requests session."""
    monkeypatch.setenv("HERMETO_HTTP__MAX_RETRIES", "7")
    monkeypatch.setattr("hermeto.core.package_managers.general._pkg_requests_session", None)

    monkeypatch.setattr("hermeto.core.config.config", None)
    config = get_config()
    assert config.http.max_retries == 7

    session = _get_pkg_requests_session()
    adapter = session.get_adapter("https://example.com")
    assert isinstance(adapter, HTTPAdapter)
    assert adapter.max_retries.total == 7


@pytest.mark.parametrize(
    "url, nonstandard_info",  # See body of function for what is standard info
    [
        (
            # Standard case
            f"git+https://github.com/monty/python@{GIT_REF}",
            None,
        ),
        (
            # Ref should be converted to lowercase
            f"git+https://github.com/monty/python@{GIT_REF.upper()}",
            {"ref": GIT_REF},  # Standard but be explicit about it
        ),
        (
            # Repo ends with .git (that is okay)
            f"git+https://github.com/monty/python.git@{GIT_REF}",
            {"url": "https://github.com/monty/python.git"},
        ),
        (
            # git://
            f"git://github.com/monty/python@{GIT_REF}",
            {"url": "git://github.com/monty/python"},
        ),
        (
            # git+git://
            f"git+git://github.com/monty/python@{GIT_REF}",
            {"url": "git://github.com/monty/python"},
        ),
        (
            # No namespace
            f"git+https://github.com/python@{GIT_REF}",
            {"url": "https://github.com/python", "namespace": ""},
        ),
        (
            # Namespace with more parts
            f"git+https://github.com/monty/python/and/the/holy/grail@{GIT_REF}",
            {
                "url": "https://github.com/monty/python/and/the/holy/grail",
                "namespace": "monty/python/and/the/holy",
                "repo": "grail",
            },
        ),
        (
            # Port should be part of host
            f"git+https://github.com:443/monty/python@{GIT_REF}",
            {"url": "https://github.com:443/monty/python", "host": "github.com:443"},
        ),
        (
            # Authentication should not be part of host
            f"git+https://user:password@github.com/monty/python@{GIT_REF}",
            {
                "url": "https://user:password@github.com/monty/python",
                "host": "github.com",  # Standard but be explicit about it
            },
        ),
        (
            # Params, query and fragment should be stripped
            f"git+https://github.com/monty/python@{GIT_REF};foo=bar?bar=baz#egg=spam",
            {
                # Standard but be explicit about it
                "url": "https://github.com/monty/python",
            },
        ),
        (
            # RubyGems case
            f"https://github.com/monty/python@{GIT_REF}",
            {
                # Standard but be explicit about it
                "url": "https://github.com/monty/python",
            },
        ),
    ],
)
def test_extract_git_info(url: str, nonstandard_info: Any) -> None:
    """Test extraction of git info from VCS URL."""
    info = {
        "url": "https://github.com/monty/python",
        "ref": GIT_REF,
        "namespace": "monty",
        "repo": "python",
        "host": "github.com",
    }
    info.update(nonstandard_info or {})
    assert general.extract_git_info(url) == info


@pytest.mark.asyncio
async def test_async_download_binary_file(tmp_path: Path) -> None:
    url = "http://example.com/file.tar"
    download_path = tmp_path / "file.tar"

    async def mock_iter_chunked(size: int) -> AsyncGenerator[bytes, None]:
        yield b"first_chunk-"
        yield b"second_chunk-"

    response, session = MagicMock(), MagicMock()
    response.content.iter_chunked = mock_iter_chunked

    async def mock_aenter() -> MagicMock:
        return response

    session.get().__aenter__.side_effect = mock_aenter

    await _async_download_binary_file(session, url, download_path, ssl_context=None)

    with open(download_path, "rb") as f:
        assert f.read() == b"first_chunk-second_chunk-"

    assert session.get.called
    assert session.get.call_args == mock.call(
        url,
        timeout=aiohttp.ClientTimeout(total=None, connect=30, sock_read=300),
        raise_for_status=True,
        ssl=None,
        headers={"User-Agent": general.USER_AGENT},
    )


@pytest.mark.asyncio
async def test_async_download_binary_file_exception(
    tmp_path: Path,
) -> None:
    url = "http://example.com/file.tar"
    download_path = tmp_path / "file.tar"

    session = MagicMock()

    exception_message = "This is a test exception message."
    session.get().__aenter__.side_effect = Exception(exception_message)

    with pytest.raises(FetchError):
        await _async_download_binary_file(session, url, download_path)


@pytest.mark.asyncio
@mock.patch("hermeto.core.package_managers.general._async_download_binary_file")
async def test_async_download_files(
    mock_download_file: MagicMock,
    tmp_path: Path,
) -> None:
    def mock_async_download_binary_file() -> MagicMock:
        async def mock_download_binary_file(
            session: aiohttp_retry.RetryClient,
            url: str,
            download_path: str,
        ) -> dict[str, str]:
            # Simulate a file download by sleeping for a random duration
            await asyncio.sleep(random.uniform(0.1, 0.5))

            # Write some dummy data to the download path
            with open(download_path, "wb") as file:
                file.write(b"Mock file content")

            # Return a dummy response indicating success
            return {"status": "success", "url": url, "download_path": download_path}

        return MagicMock(side_effect=mock_download_binary_file)

    files_to_download = {
        "file1": str(tmp_path / "path1"),
        "file2": str(tmp_path / "path2"),
        "file3": str(tmp_path / "path3"),
    }

    concurrency_limit = 2

    mock_download_file.return_value = mock_async_download_binary_file

    await async_download_files(files_to_download, concurrency_limit)

    assert mock_download_file.call_count == 3

    # Assert that mock_download_file was called with the correct arguments
    for call in mock_download_file.mock_calls:
        _, file, path = call.args
        assert (file, path) in files_to_download.items()


@pytest.mark.asyncio
async def test_async_download_preserves_redirect_url_encoding(tmp_path: Path) -> None:
    """Redirect URLs with percent-encoded query params must not be re-quoted."""
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    async def redirect_handler(request: web.Request) -> web.Response:
        return web.Response(
            status=302,
            headers={"Location": "/target?ResponseContentType=text%2Fplain"},
        )

    # we purposefully return the raw redirect URL in the body to verify what aiohttp did with it
    async def target_handler(request: web.Request) -> web.Response:
        return web.Response(status=200, body=request.raw_path.encode())

    app = web.Application()
    app.router.add_get("/redirect", redirect_handler)
    app.router.add_get("/target", target_handler)

    async with TestServer(app) as server:
        url = str(server.make_url("/redirect"))
        download_path = tmp_path / "artifact"
        await async_download_files({url: str(download_path)}, concurrency_limit=1)
        assert b"text%2Fplain" in download_path.read_bytes()


class TestRetryAfterJitterRetry:
    _FALLBACK_TIMEOUT = 1.0

    @pytest.fixture()
    def retry(self) -> RetryAfterJitterRetry:
        return RetryAfterJitterRetry()

    @pytest.fixture()
    def mock_response(self) -> mock.Mock:
        resp = mock.Mock(spec=aiohttp_retry.ClientResponse)
        resp.headers = {}
        return resp

    @pytest.mark.parametrize(
        "retry_after, expected",
        [
            pytest.param("5", 5.0, id="integer"),
            pytest.param("0", 0.0, id="zero"),
            pytest.param("2.5", 2.5, id="float"),
        ],
    )
    def test_get_timeout_valid_seconds(
        self,
        retry: RetryAfterJitterRetry,
        mock_response: mock.Mock,
        retry_after: str,
        expected: float,
    ) -> None:
        mock_response.headers = {"Retry-After": retry_after}
        assert retry.get_timeout(attempt=1, response=mock_response) == expected

    def test_get_timeout_valid_http_date(
        self,
        retry: RetryAfterJitterRetry,
        mock_response: mock.Mock,
    ) -> None:
        future = time.time() + 10
        mock_response.headers = {"Retry-After": formatdate(future, usegmt=True)}
        timeout = retry.get_timeout(attempt=1, response=mock_response)
        assert timeout == pytest.approx(10, abs=1)

    def test_get_timeout_capped_at_max_timeout(self, mock_response: mock.Mock) -> None:
        retry = RetryAfterJitterRetry(max_timeout=10.0)
        mock_response.headers = {"Retry-After": "60"}
        assert retry.get_timeout(attempt=1, response=mock_response) == 10.0

    @pytest.mark.parametrize(
        "headers",
        [
            pytest.param({}, id="no-header"),
            pytest.param({"Retry-After": "-5"}, id="negative"),
            pytest.param({"Retry-After": "not-a-number"}, id="unparseable"),
        ],
    )
    @mock.patch("aiohttp_retry.JitterRetry.get_timeout", return_value=_FALLBACK_TIMEOUT)
    def test_get_timeout_falls_back_to_jitter(
        self,
        mock_get_timeout: mock.Mock,
        retry: RetryAfterJitterRetry,
        mock_response: mock.Mock,
        headers: dict[str, str],
    ) -> None:
        mock_response.headers = headers
        assert retry.get_timeout(attempt=1, response=mock_response) == self._FALLBACK_TIMEOUT

    @mock.patch("aiohttp_retry.JitterRetry.get_timeout", return_value=_FALLBACK_TIMEOUT)
    def test_get_timeout_no_response_falls_back_to_jitter(
        self, mock_get_timeout: mock.Mock, retry: RetryAfterJitterRetry
    ) -> None:
        assert retry.get_timeout(attempt=1, response=None) == self._FALLBACK_TIMEOUT


def test_download_binary_file_closes_response_on_error(tmp_path: Path) -> None:
    mock_session = mock.MagicMock()
    mock_cm = mock_session.get.return_value
    mock_response = mock_cm.__enter__.return_value
    mock_response.raise_for_status.side_effect = requests.HTTPError("500")

    with mock.patch(
        "hermeto.core.package_managers.general._get_pkg_requests_session",
        return_value=mock_session,
    ):
        with pytest.raises(FetchError):
            download_binary_file("http://example.org/file.tar.gz", tmp_path / "file.tar.gz")

    mock_cm.__enter__.assert_called_once()
    mock_cm.__exit__.assert_called_once()


@pytest.mark.parametrize("max_retries", [0, 2])
def test_deferred_retry_stop_matches_max_retries_plus_initial(
    monkeypatch: pytest.MonkeyPatch, max_retries: int
) -> None:
    monkeypatch.setenv("HERMETO_HTTP__MAX_RETRIES", str(max_retries))
    monkeypatch.setattr("hermeto.core.config.config", None)
    stop_strategy = general.stop_after_attempt_with_attempt_number_evalutaion_deferred()

    attempts = 0
    while True:
        attempts += 1
        state = mock.Mock(attempt_number=attempts)
        if stop_strategy(state):
            break

    assert attempts == max_retries + 1


@pytest.mark.asyncio
async def test_async_download_files_cancels_pending_tasks_on_final_gather_error(
    tmp_path: Path,
) -> None:
    cancelled_events: list[str] = []

    async def fake_download(
        _session: aiohttp_retry.RetryClient,
        url: str,
        _download_path: str,
        **_kwargs: Any,
    ) -> None:
        if url == "fail":
            await asyncio.sleep(0.01)
            raise RuntimeError("boom")
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled_events.append(url)
            raise

    with mock.patch(
        "hermeto.core.package_managers.general._async_download_binary_file",
        side_effect=fake_download,
    ):
        with pytest.raises(RuntimeError):
            await async_download_files(
                {"fail": str(tmp_path / "a"), "slow": str(tmp_path / "b")},
                concurrency_limit=2,
            )

    assert cancelled_events == ["slow"]
