from sqlalchemy.exc import OperationalError

from app import __version__
from app.db.session import get_db
from app.main import app


def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "VidFuse-V3 API"
    assert body["version"] == __version__
    assert body["health"] == "/api/v1/health"


def test_health_ok(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": __version__, "database": "ok"}


def test_health_reports_database_failure_without_leaking_details(client):
    class BrokenSession:
        def execute(self, *args, **kwargs):
            raise OperationalError("SELECT 1", {}, Exception("secret-connection-detail"))

        def close(self):
            pass

    app.dependency_overrides[get_db] = lambda: BrokenSession()
    response = client.get("/api/v1/health")
    assert response.status_code == 503
    assert response.json()["database"] == "unavailable"
    assert response.json()["status"] == "degraded"
    assert "secret-connection-detail" not in response.text


def test_cors_allows_configured_origin_only(client):
    headers = {"Access-Control-Request-Method": "GET"}
    allowed = client.options("/api/v1/health", headers={**headers, "Origin": "http://localhost:5173"})
    denied = client.options("/api/v1/health", headers={**headers, "Origin": "http://evil.example"})
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert "access-control-allow-origin" not in denied.headers
