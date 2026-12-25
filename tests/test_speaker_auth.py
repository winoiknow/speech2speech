"""Speaker-ID admin sign-in: landing page and stale OIDC callbacks."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("authlib")
pytest.importorskip("itsdangerous")
fastapi = pytest.importorskip("fastapi")
pytest.importorskip("multipart")

from fastapi.testclient import TestClient  # noqa: E402
from starlette.middleware.sessions import SessionMiddleware  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speaker-id"))

from app import auth, main  # noqa: E402


@pytest.fixture
def client(monkeypatch):
    config = auth.AuthConfig(
        oidc_enabled=True,
        oidc_discovery_url="https://idp.invalid/.well-known/openid-configuration",
        oidc_client_id="id",
        oidc_client_secret="secret",
        local_admin_token="admin-token",
        session_secret="test",
    )
    monkeypatch.setattr(auth, "_config", config)
    monkeypatch.setattr(auth, "_oauth", None)
    app = fastapi.FastAPI()
    app.add_middleware(SessionMiddleware, secret_key="test")
    app.include_router(auth.router)
    return TestClient(app, follow_redirects=False)


def test_root_goes_to_enroll():
    response = TestClient(main.app, follow_redirects=False).get("/")
    assert (response.status_code, response.headers["location"]) == (303, "/enroll")


def test_stale_callback_without_session_starts_over(client):
    response = client.get("/auth/oidc/callback?code=x&state=old")
    assert (response.status_code, response.headers["location"]) == (303, "/auth/login?expired=1")
    assert "sign in again" in client.get(response.headers["location"]).text


def test_stale_callback_keeps_existing_session(client):
    assert client.post("/auth/local", data={"token": "admin-token"}).status_code == 303
    response = client.get("/auth/oidc/callback?code=x&state=old")
    assert (response.status_code, response.headers["location"]) == (303, "/enroll")
