from datetime import timedelta

import jwt
from sqlalchemy import select

from app.core.config import get_settings
from app.core.security import create_access_token
from app.models import User

PASSWORD = "Correct-horse-9"


def register(client, email="alice@example.com", name="Alice", password=PASSWORD):
    return client.post("/api/v1/auth/register", json={"name": name, "email": email, "password": password})


def login(client, email="alice@example.com", password=PASSWORD):
    return client.post("/api/v1/auth/login", json={"email": email, "password": password})


def auth_header(token):
    return {"Authorization": f"Bearer {token}"}


# ---------- registration ----------

def test_register_success_returns_safe_profile_only(client):
    response = register(client)
    assert response.status_code == 201
    body = response.json()
    assert set(body) == {"id", "name", "email", "is_active", "created_at"}
    assert body["email"] == "alice@example.com"
    assert body["name"] == "Alice"
    assert body["is_active"] is True
    assert body["created_at"].endswith("Z") or "+00:00" in body["created_at"]
    assert "password" not in response.text.lower()


def test_email_is_normalised_and_duplicates_are_rejected_case_insensitively(client, db_session):
    assert register(client, email="  Alice@Example.COM ").status_code == 201
    assert db_session.scalar(select(User.email)) == "alice@example.com"
    duplicate = register(client, email="ALICE@example.com")
    assert duplicate.status_code == 409
    assert db_session.query(User).count() == 1


def test_register_rejects_invalid_emails(client):
    for bad in ["not-an-email", "a@", "@example.com", "a b@example.com", ""]:
        assert register(client, email=bad).status_code == 422, bad


def test_register_rejects_invalid_passwords_and_never_echoes_them(client):
    cases = {
        "short1": "too short",
        "onlyletters": "no digit",
        "12345678901": "no letter",
        "a1" * 65: "too long (130 chars)",
    }
    for password, why in cases.items():
        response = register(client, password=password)
        assert response.status_code == 422, why
        assert password not in response.text, f"password echoed back: {why}"


def test_register_rejects_missing_or_blank_name(client):
    assert client.post("/api/v1/auth/register", json={"email": "a@example.com", "password": PASSWORD}).status_code == 422
    assert register(client, name="   ").status_code == 422


def test_plaintext_password_is_never_stored(client, db_session):
    register(client)
    user = db_session.scalar(select(User))
    assert user.hashed_password.startswith("$argon2id$")
    assert PASSWORD not in user.hashed_password
    row_as_text = " ".join(str(v) for v in (user.id, user.name, user.email, user.hashed_password))
    assert PASSWORD not in row_as_text


# ---------- login ----------

def test_login_success_returns_valid_bearer_token(client):
    user_id = register(client).json()["id"]
    response = login(client, email="ALICE@example.com ")  # normalised the same way as registration
    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] == get_settings().access_token_expire_minutes * 60
    claims = jwt.decode(
        body["access_token"], get_settings().jwt_secret_key.get_secret_value(), algorithms=["HS256"]
    )
    assert claims["sub"] == str(user_id)


def test_login_with_wrong_password_and_unknown_email_give_the_same_answer(client):
    register(client)
    wrong_password = login(client, password="Wrong-horse-9")
    unknown_email = login(client, email="nobody@example.com")
    assert wrong_password.status_code == unknown_email.status_code == 401
    assert wrong_password.json() == unknown_email.json() == {"detail": "Incorrect email or password"}
    assert wrong_password.headers["www-authenticate"] == "Bearer"
    assert "access_token" not in wrong_password.text


def test_login_rejects_malformed_input(client):
    assert client.post("/api/v1/auth/login", json={"email": "a@example.com"}).status_code == 422
    assert login(client, email="not-an-email").status_code == 401  # just wrong credentials


def test_inactive_user_cannot_log_in_even_with_correct_password(client, db_session):
    register(client)
    db_session.scalar(select(User)).is_active = False
    db_session.commit()
    response = login(client)
    assert response.status_code == 403
    assert "access_token" not in response.text


# ---------- current user ----------

def test_me_returns_the_authenticated_users_profile(client):
    registered = register(client).json()
    token = login(client).json()["access_token"]
    response = client.get("/api/v1/auth/me", headers=auth_header(token))
    assert response.status_code == 200
    assert response.json() == registered
    assert "hashed_password" not in response.text


def test_me_without_authorization_header_is_401(client):
    response = client.get("/api/v1/auth/me")
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_me_rejects_wrong_scheme_and_malformed_tokens(client):
    assert client.get("/api/v1/auth/me", headers={"Authorization": "Basic abc"}).status_code == 401
    assert client.get("/api/v1/auth/me", headers={"Authorization": "Bearer"}).status_code == 401
    assert client.get("/api/v1/auth/me", headers=auth_header("not.a.jwt")).status_code == 401
    assert client.get("/api/v1/auth/me", headers=auth_header("garbage")).status_code == 401


def test_me_rejects_expired_token(client):
    user_id = register(client).json()["id"]
    expired = create_access_token(user_id, expires_delta=timedelta(seconds=-5))
    assert client.get("/api/v1/auth/me", headers=auth_header(expired)).status_code == 401


def test_me_rejects_token_signed_with_wrong_secret(client):
    user_id = register(client).json()["id"]
    good = create_access_token(user_id)
    claims = jwt.decode(good, options={"verify_signature": False})
    forged = jwt.encode(claims, "y" * 40, algorithm="HS256")
    assert client.get("/api/v1/auth/me", headers=auth_header(forged)).status_code == 401


def test_me_rejects_valid_token_for_a_user_that_no_longer_exists(client):
    assert client.get("/api/v1/auth/me", headers=auth_header(create_access_token(999))).status_code == 401


def test_me_rejects_token_of_user_deactivated_after_login(client, db_session):
    register(client)
    token = login(client).json()["access_token"]
    db_session.scalar(select(User)).is_active = False
    db_session.commit()
    assert client.get("/api/v1/auth/me", headers=auth_header(token)).status_code == 403
