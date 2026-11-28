from fastapi.routing import APIRoute


def test_graph_routes_require_the_existing_superuser_policy(monkeypatch):
    monkeypatch.setenv("SECRET_KEY", "local-configuration-for-router-policy-tests")
    monkeypatch.setenv("TIDB_DATABASE", "router_policy_fixture")

    from app.api.admin_routes.knowledge_base.graph.knowledge.routes import router
    from app.auth.users import current_superuser

    graph_routes = [route for route in router.routes if isinstance(route, APIRoute)]
    assert graph_routes
    for route in graph_routes:
        assert any(
            dep.call is current_superuser for dep in route.dependant.dependencies
        ), route.name


def test_graph_stream_uses_application_origin_policy(monkeypatch):
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.testclient import TestClient

    monkeypatch.setenv("SECRET_KEY", "local-configuration-for-router-policy-tests")
    monkeypatch.setenv("TIDB_DATABASE", "router_policy_fixture")

    from app.api.admin_routes.knowledge_base.graph import routes
    from app.api.deps import get_db_session
    from app.auth.users import current_superuser

    class EmptyGraph:
        def stream_entire_knowledge_graph(self, chunk_size):
            return iter(())

    monkeypatch.setattr(
        routes.knowledge_base_repo, "must_get", lambda session, kb_id: object()
    )
    monkeypatch.setattr(
        routes, "get_kb_tidb_graph_store", lambda session, kb: EmptyGraph()
    )

    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[current_superuser] = lambda: object()
    app.dependency_overrides[get_db_session] = lambda: object()
    allowed = "https://console.example.test"
    app.add_middleware(CORSMiddleware, allow_origins=[allowed], allow_credentials=True)

    with TestClient(app) as client:
        for origin, expected in [
            (allowed, allowed),
            ("https://other.example.test", None),
            (None, None),
        ]:
            headers = {"Origin": origin} if origin else {}
            response = client.get(
                "/admin/knowledge_bases/1/graph/entire_graph/stream", headers=headers
            )
            assert response.status_code == 200
            assert response.headers.get("access-control-allow-origin") == expected
            assert response.headers["content-type"].startswith("text/event-stream")
            assert '"type": "complete"' in response.text
