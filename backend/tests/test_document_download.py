from types import SimpleNamespace

import pytest
from app.auth.users import optional_current_user
from tests.document_fixtures import download  # noqa: F401


def test_public_citation_serves_the_original_upload(download):
    client, _, _, chat_id, _ = download
    response = client.get("/documents/1/download", params={"chat_id": str(chat_id)})
    assert response.status_code == 200
    assert response.content == b"Guide\n"
    assert (
        response.headers["content-disposition"]
        == "attachment; filename*=UTF-8''Guide.txt"
    )
    assert response.headers["cache-control"] == "private, no-store"


def test_private_citation_requires_the_owner(download):
    client, app, engine, chat_id, owner_id = download
    with engine.begin() as conn:
        conn.exec_driver_sql("UPDATE chats SET visibility=0")
    url = f"/documents/1/download?chat_id={chat_id}"
    assert client.get(url).status_code == 404
    app.dependency_overrides[optional_current_user] = lambda: SimpleNamespace(
        id=owner_id, is_verified=True, is_active=True, is_superuser=False
    )
    assert client.get(url).content == b"Guide\n"


@pytest.mark.parametrize(
    "setting",
    [
        "UPDATE chat_engines SET engine_options = '{\"hide_sources\":true}'",
        "UPDATE chats SET engine_options = '{\"hide_sources\":true}'",
        "UPDATE chat_engines SET is_public=0",
        "UPDATE data_sources SET user_id=NULL",
        "UPDATE data_sources SET data_source_type='web_sitemap'",
        "UPDATE data_sources SET deleted_at='2025-01-01'",
        "UPDATE uploads SET user_id='another-operator'",
        "UPDATE chats SET deleted_at='2025-01-01'",
        "UPDATE chat_messages SET sources='[]'",
    ],
)
def test_citation_policy_is_read_at_download_time(download, setting):
    client, _, engine, chat_id, _ = download
    with engine.begin() as conn:
        conn.exec_driver_sql(setting)
    assert (
        client.get(
            "/documents/1/download", params={"chat_id": str(chat_id)}
        ).status_code
        == 404
    )


def test_admin_document_table_can_download_without_chat(download):
    client, app, _, _, owner_id = download
    assert client.get("/documents/1/download").status_code == 404
    app.dependency_overrides[optional_current_user] = lambda: SimpleNamespace(
        id=owner_id, is_verified=True, is_active=True, is_superuser=True
    )
    assert client.get("/documents/1/download").content == b"Guide\n"
