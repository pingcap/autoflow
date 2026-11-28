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
