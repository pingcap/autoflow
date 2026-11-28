from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi import HTTPException, Response
import httpx
import pytest
from pydantic import ValidationError

from app.api.routes.chat import chat_challenge
from app.core.config import settings
from app.security import generation
from app.security.chat_challenge import ChatChallengeConfig, verify_chat_challenge


def config(mode="v3", **options):
    args = {
        "mode": mode,
        "site_key": "public-fixture",
        "verifier_key": "private-fixture",
        "hostnames": ["chat.example"],
        **options,
    }
    if mode == "enterprise":
        args.setdefault("project_id", "fixture-project")
    return ChatChallengeConfig(**args)


@pytest.mark.parametrize("mode", ["v3", "enterprise"])
def test_verifies_provider_contracts_with_server_selected_action(mode, monkeypatch):
    issued = datetime.now(UTC).isoformat()

    def post(_client, url, **kwargs):
        if mode == "v3":
            assert url == "https://www.google.com/recaptcha/api/siteverify"
            assert kwargs == {
                "data": {"secret": "private-fixture", "response": "fixture-token"}
            }
            body = {
                "success": True,
                "action": "chat",
                "hostname": "chat.example",
                "score": 0.8,
                "challenge_ts": issued,
            }
        else:
            assert (
                url
                == "https://recaptchaenterprise.googleapis.com/v1/projects/fixture-project/assessments"
            )
            assert kwargs == {
                "headers": {"X-Goog-Api-Key": "private-fixture"},
                "json": {
                    "event": {
                        "siteKey": "public-fixture",
                        "token": "fixture-token",
                        "expectedAction": "chat",
                    }
                },
            }
            body = {
                "tokenProperties": {
                    "valid": True,
                    "action": "chat",
                    "hostname": "chat.example",
                    "createTime": issued,
                },
                "riskAnalysis": {"score": 0.8},
            }
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.Client, "post", post)
    verify_chat_challenge(config(mode), "fixture-token")


@pytest.mark.parametrize(
    "override",
    [
        {"hostname": "other.example"},
        {"action": "other"},
        {"score": 0.1},
        {"score": True},
        {"score": None},
        {"success": False},
        {"challenge_ts": (datetime.now(UTC) - timedelta(minutes=3)).isoformat()},
    ],
)
def test_guest_verification_requires_host_action_score_and_freshness(
    override, monkeypatch
):
    body = {
        "success": True,
        "action": "chat",
        "hostname": "chat.example",
        "score": 0.9,
        "challenge_ts": datetime.now(UTC).isoformat(),
        **override,
    }
    monkeypatch.setattr(
        httpx.Client,
        "post",
        lambda self, url, **kw: httpx.Response(
            200, json=body, request=httpx.Request("POST", url)
        ),
    )
    with pytest.raises(HTTPException) as err:
        verify_chat_challenge(config(), "fixture-token")
    assert err.value.status_code == 403


def test_verifier_unavailable_and_configuration_is_public_only(monkeypatch):
    conf = config("enterprise")
    monkeypatch.setattr(settings, "CHAT_RECAPTCHA", conf)
    response = Response()
    assert chat_challenge(response, None) == {
        "mode": "enterprise",
        "site_key": "public-fixture",
    }
    assert "no-store" in response.headers["Cache-Control"]
    assert chat_challenge(response, object()) == {"mode": "off"}
    monkeypatch.setattr(
        httpx.Client, "post", Mock(side_effect=httpx.ReadTimeout("fixture"))
    )
    with pytest.raises(HTTPException) as err:
        verify_chat_challenge(conf, "fixture-token")
    assert err.value.status_code == 503
    for options in (
        {"hostnames": []},
        {"hostnames": ["*.example"]},
        {"project_id": "not/valid"},
        {"verifier_key": ""},
    ):
        with pytest.raises(ValidationError):
            config(**options)


def test_guest_reservations_released_and_signed_in_users_use_existing_quota(
    monkeypatch,
):
    limiter = Mock()
    monkeypatch.setattr(generation, "get_generation_limiter", lambda: limiter)
    monkeypatch.setattr(generation, "client_ip", lambda *_: "192.0.2.1")
    monkeypatch.setattr(settings, "CHAT_RECAPTCHA", config())
    request = SimpleNamespace(headers={}, state=SimpleNamespace(browser_id="guest"))
    guest = generation.GenerationScope(request, None)
    for _ in range(2):
        with pytest.raises(HTTPException) as err:
            guest.admit()
        assert err.value.status_code == 403 and guest.lease is None
    assert limiter.acquire.return_value.close.call_count == 2
    user = generation.GenerationScope(request, SimpleNamespace(id="user"))
    user.admit()
    assert user.lease is limiter.acquire.return_value
    user.close()
