from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from app.rag.datasource import web_base, web_single_page, web_sitemap
from app.security.crawl_http import CrawlHTTP, CrawlRejected, private_source_origins
from app.security.crawl_worker import sitemap_urls


def page(url):
    return {"url": url, "title": "Guide", "content": "Public documentation"}


def test_normal_single_and_legacy_inputs_and_url_count():
    for config in (
        {"url": "https://example.test/guide"},
        {"urls": ["https://example.test/guide"]},
    ):
        assert web_single_page.WebSinglePageConfig.model_validate(config).urls == [
            "https://example.test/guide"
        ]
    with pytest.raises(ValidationError):
        web_single_page.WebSinglePageConfig.model_validate(
            {"urls": ["https://example.test/page"] * 201}
        )


def test_partial_import_keeps_successes_and_skips_duplicate_inputs(monkeypatch):
    urls = [
        "https://example.test/missing",
        "https://example.test/guide",
        "https://example.test/guide",
    ]
    fetch = Mock(side_effect=[CrawlRejected("Unavailable"), page(urls[1])])
    monkeypatch.setattr(web_base, "crawl", fetch)
    docs = list(web_base.load_web_documents(3, 7, urls))
    assert [
        (d.source_uri, d.knowledge_base_id, d.data_source_id, d.content) for d in docs
    ] == [(urls[1], 3, 7, "Public documentation")]
    assert len(docs[0].hash) == 32
    assert fetch.call_count == 2
    assert all(0 < call.kwargs["timeout"] <= 45 for call in fetch.call_args_list)
    fetch.side_effect = CrawlRejected("Unavailable")
    with pytest.raises(CrawlRejected):
        list(web_base.load_web_documents(3, 7, [urls[0]]))


def test_sitemap_counts_entries_before_importing(monkeypatch):
    base = "https://example.test/sitemap.xml"
    response = SimpleNamespace(
        url=base, status=200, body=b"<urlset><url><loc>/guide</loc></url></urlset>"
    )
    monkeypatch.setattr(CrawlHTTP, "fetch", lambda *args: response)
    assert sitemap_urls(base) == ["https://example.test/guide"]
    response.body = b"<urlset>" + b"<url><loc>/guide</loc></url>" * 201 + b"</urlset>"
    with pytest.raises(CrawlRejected):
        sitemap_urls(base)


def test_private_permission_is_bound_to_the_configured_source(monkeypatch):
    private = "https://docs.example.test"
    public = "https://www.example.test"
    assert private_source_origins(private + "/index", [private]) == (private,)
    assert private_source_origins(public + "/index", [private]) == ()
    monkeypatch.setattr(
        web_sitemap.settings, "CRAWLER_ALLOWED_PRIVATE_ORIGINS", [private]
    )
    fetch = Mock(return_value=[public + "/guide"])
    load = Mock(return_value=iter(()))
    monkeypatch.setattr(web_sitemap, "extract_urls_from_sitemap", fetch)
    monkeypatch.setattr(web_sitemap, "load_web_documents", load)
    source = web_sitemap.WebSitemapDataSource(
        None, 3, 7, None, {"url": public + "/sitemap.xml"}
    )
    list(source.load_documents())
    assert load.call_args.args[-1] == ()
    load.reset_mock()
    source = web_sitemap.WebSitemapDataSource(
        None, 3, 7, None, {"url": private + "/sitemap.xml"}
    )
    with pytest.raises(CrawlRejected):
        list(source.load_documents())
    load.assert_not_called()


@pytest.mark.parametrize("encoding", ["identity", "gzip", "deflate"])
def test_usual_response_encodings_share_the_same_output_budget(encoding, monkeypatch):
    import gzip
    import zlib
    from app.security import crawl_http

    content = b"ordinary documentation text"
    encoded = {
        "identity": content,
        "gzip": gzip.compress(content),
        "deflate": zlib.compress(content),
    }[encoding]
    response = SimpleNamespace(iter_stream=lambda: iter([encoded[:8], encoded[8:]]))
    headers = {"content-encoding": encoding}
    http = CrawlHTTP()
    assert http.read_body(response, headers) == content
    monkeypatch.setattr(crawl_http, "MAX_PAGE_BYTES", http.decoded + 2)
    with pytest.raises(CrawlRejected):
        http.read_body(response, headers)


def test_mislabeled_document_is_reported_as_a_failed_import():
    response = SimpleNamespace(iter_stream=lambda: iter([b"Plain fixture text"]))
    with pytest.raises(CrawlRejected, match="Invalid compressed document"):
        CrawlHTTP().read_body(response, {"content-encoding": "gzip"})


def test_worker_receives_only_its_rendering_environment(monkeypatch):
    from app.security import crawler

    process = Mock(returncode=0)
    process.poll.return_value = 0
    process.communicate.return_value = (b'{"result":{"title":"fixture"}}', b"")
    spawn = Mock(return_value=process)
    monkeypatch.setattr(crawler.subprocess, "Popen", spawn)
    monkeypatch.setenv("SYNTHETIC_SERVICE_SETTING", "fixture")
    assert crawler.crawl("https://example.test/guide")["title"] == "fixture"
    environment = spawn.call_args.kwargs["env"]
    assert "SYNTHETIC_SERVICE_SETTING" not in environment
    assert environment["HOME"] == environment["TMPDIR"]
    assert spawn.call_args.kwargs["start_new_session"]
    assert process.communicate.call_args.kwargs["timeout"] == 45


def test_timeout_finishes_the_child_before_reporting_the_error(monkeypatch):
    from app.security import crawler

    process = Mock()
    process.poll.return_value = 1
    process.communicate.side_effect = crawler.subprocess.TimeoutExpired("worker", 1)
    stop = Mock()
    monkeypatch.setattr(crawler.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(crawler, "terminate_crawl", stop)
    with pytest.raises(CrawlRejected, match="deadline"):
        crawler.crawl("https://example.test/guide", timeout=1)
    stop.assert_called_once_with(process)


def test_public_address_classification_uses_routable_unicast():
    from app.security.crawl_http import public_address

    import ipaddress

    site_local = ipaddress.IPv6Network("fec0::/10")
    assert not public_address(str(site_local.network_address))
    assert not public_address(str(site_local.broadcast_address))
    assert public_address("8.8.8.8")
    assert public_address("2001:4860:4860::8888")
    for reserved in ["127.0.0.1", "::1", "192.0.2.1", "2001:db8::1", "224.0.0.1"]:
        assert not public_address(reserved)


def test_create_and_nested_create_validate_web_sources_before_queueing():
    from app.api.admin_routes.knowledge_base.models import (
        KBDataSourceCreate,
        KnowledgeBaseCreate,
    )

    item = {
        "name": "Guide",
        "data_source_type": "web_single_page",
        "config": {"url": "https://example.test/guide"},
    }
    assert KBDataSourceCreate.model_validate(item).config == {
        "urls": ["https://example.test/guide"]
    }
    assert KnowledgeBaseCreate(name="Docs", data_sources=[item]).data_sources[
        0
    ].config == {"urls": ["https://example.test/guide"]}
    for kind in ("web_sitemap", "web_single_page"):
        invalid = {
            **item,
            "data_source_type": kind,
            "config": {"url": "https://example.test:8080/guide"},
        }
        with pytest.raises(ValidationError):
            KBDataSourceCreate.model_validate(invalid)
        with pytest.raises(ValidationError):
            KnowledgeBaseCreate(name="Docs", data_sources=[invalid])
    assert KBDataSourceCreate(
        name="Upload", data_source_type="file", config=[{"file_id": 7}]
    ).config == [{"file_id": 7}]


def test_web_source_api_rejects_invalid_registration_before_any_write(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.api import deps
    from app.api.admin_routes.knowledge_base import routes as knowledge_bases
    from app.api.admin_routes.knowledge_base.data_source import routes as data_sources

    app = FastAPI()
    app.include_router(knowledge_bases.operator_router)
    app.include_router(data_sources.operator_router)
    session = Mock()
    app.dependency_overrides[deps.get_db_session] = lambda: session
    app.dependency_overrides[deps.knowledge_base_operator] = lambda: SimpleNamespace(
        id=7, is_superuser=True
    )
    create = Mock()
    queue = Mock()
    monkeypatch.setattr(data_sources.knowledge_base_repo, "add_kb_datasource", create)
    monkeypatch.setattr(
        data_sources.import_documents_from_kb_datasource, "delay", queue
    )
    item = {
        "name": "Docs",
        "data_source_type": "web_sitemap",
        "config": {"url": "https://example.test:8080/sitemap.xml"},
    }
    with TestClient(app) as client:
        assert (
            client.post("/admin/knowledge_bases/1/datasources", json=item).status_code
            == 422
        )
        assert (
            client.post(
                "/admin/knowledge_bases", json={"name": "Docs", "data_sources": [item]}
            ).status_code
            == 422
        )
    assert not session.mock_calls
    create.assert_not_called()
    queue.assert_not_called()
