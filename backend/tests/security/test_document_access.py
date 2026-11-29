from io import BytesIO
from unittest.mock import Mock

import pytest

from app.api.routes import document
from app.auth.browser_session import create_browser_session
from app.core.config import settings
from app.file_storage.local import LocalFileStorage
from tests.document_fixtures import download  # noqa: F401


@pytest.mark.parametrize("public", [False, True])
def test_cited_download_is_available_to_owner_or_explicit_public_share(
    download, public, monkeypatch
):
    client, _, engine, chat_id, _ = download
    guest, cookie = create_browser_session(settings.SECRET_KEY.get_secret_value())
    with engine.begin() as conn:
        conn.exec_driver_sql(
            "UPDATE chats SET user_id=NULL, browser_id=?, visibility=?",
            (guest, int(public)),
        )
    url = f"/documents/1/download?chat_id={chat_id}"
    if not public:
        storage = Mock()
        with monkeypatch.context() as m:
            m.setattr(document, "get_file_storage", storage)
            assert client.get(url).status_code == 404
            storage.assert_not_called()
        client.cookies.clear()
        client.cookies.set(settings.BROWSER_ID_COOKIE_NAME, cookie)
    response = client.get(url)
    assert response.content == b"Guide\n"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["cache-control"] == "private, no-store"


def test_local_storage_rejects_escape_and_symlink_targets(monkeypatch, tmp_path):
    root = tmp_path / "storage"
    root.mkdir()
    outside = tmp_path / "secret"
    outside.write_text("outside")
    (root / "link").symlink_to(outside)
    from app.file_storage.local import settings

    monkeypatch.setattr(settings, "LOCAL_FILE_STORAGE_PATH", str(root))
    storage = LocalFileStorage()
    for name in ["../secret", str(outside), "link", "."]:
        with pytest.raises(ValueError, match="Invalid storage path"):
            storage.open(name)
    storage.save("uploads/file.txt", BytesIO(b"allowed"))
    with storage.open("uploads/file.txt") as result:
        assert result.read() == b"allowed"
