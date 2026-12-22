def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["profile"] == "quick"


def test_unknown_api_route_is_404_not_spa(client):
    assert client.get("/api/does-not-exist").status_code == 404


def test_spa_fallback_serves_index_for_client_routes(client):
    from croppulse_api.config import load_settings

    dist = load_settings().frontend_dist
    for path in ["/", "/scan", "/compare/abc", "/history", "/evaluation"]:
        r = client.get(path)
        if dist.exists():
            assert r.status_code == 200 and "<div id=\"root\">" in r.text
        else:
            assert r.status_code == 503
