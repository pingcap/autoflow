from app.security.langfuse_settings import DEFAULT_HOST
from app.utils.tracing import LangfuseContextManager


def test_cloud_collectors_require_pinned_public_addresses():
    from app.security.langfuse_http import langfuse_http_client
    from app.security.crawl_http import PinnedNetworkBackend

    with langfuse_http_client(DEFAULT_HOST) as client:
        delegate = client._transport.network.delegate
        assert isinstance(delegate, PinnedNetworkBackend) and not delegate.allow_private


def test_disabled_chat_needs_no_sdk_client():
    manager = LangfuseContextManager(None)
    with manager.observe(trace_name="offline") as trace:
        trace.update(input="fixture")
        with manager.span() as span:
            span.end(output="fixture")
    assert manager.trace_url is None and manager.trace_id is None
