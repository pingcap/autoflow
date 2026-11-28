"""Verify deployment-configured challenges before guest model generation."""

from datetime import UTC, datetime, timedelta
from typing import Literal

import httpx
from fastapi import HTTPException
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)

ACTION = "chat"


class ChatChallengeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    mode: Literal["v3", "enterprise"]
    site_key: str = Field(pattern=r"^[A-Za-z0-9_-]{1,256}$")
    verifier_key: SecretStr
    hostnames: set[str] = Field(min_length=1)
    min_score: float = Field(default=0.5, ge=0, le=1, allow_inf_nan=False)
    project_id: str | None = Field(
        default=None, pattern=r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$"
    )

    @field_validator("hostnames")
    @classmethod
    def normalize_hosts(cls, hosts):
        normalized = {host.lower().rstrip(".") for host in hosts}
        for host in normalized:
            if (
                not host
                or len(host) > 253
                or any(
                    not label
                    or len(label) > 63
                    or not label.isascii()
                    or not label.replace("-", "").isalnum()
                    or label.startswith("-")
                    or label.endswith("-")
                    for label in host.split(".")
                )
            ):
                raise ValueError("Expected an exact DNS hostname")
        return normalized

    @model_validator(mode="after")
    def check_credentials(self):
        if not self.verifier_key.get_secret_value().strip():
            raise ValueError("Configure the server verification credential")
        if (self.mode == "enterprise") != bool(self.project_id):
            raise ValueError("Set project_id only for an Enterprise assessment")
        return self


def verify_chat_challenge(config: ChatChallengeConfig, token: str | None):
    denied = "Chat verification failed. Try again."
    if (
        not token
        or len(token) > 8192
        or not token.isascii()
        or any(c.isspace() for c in token)
    ):
        raise HTTPException(403, denied)
    try:
        # Fixed TLS origins. Do not forward cookies, prompts or client addresses.
        with httpx.Client(
            timeout=4.0, trust_env=False, follow_redirects=False
        ) as client:
            credential = config.verifier_key.get_secret_value()
            if config.mode == "v3":
                response = client.post(
                    "https://www.google.com/recaptcha/api/siteverify",
                    data={"secret": credential, "response": token},
                )
            else:
                response = client.post(
                    f"https://recaptchaenterprise.googleapis.com/v1/projects/{config.project_id}/assessments",
                    headers={"X-Goog-Api-Key": credential},
                    json={
                        "event": {
                            "token": token,
                            "siteKey": config.site_key,
                            "expectedAction": ACTION,
                        }
                    },
                )
            response.raise_for_status()
            body = response.json()
        if config.mode == "v3":
            valid, host, action = (
                body.get("success"),
                body.get("hostname"),
                body.get("action"),
            )
            score, created = body.get("score"), body.get("challenge_ts")
        else:
            properties = body.get("tokenProperties", {})
            valid, host, action = (
                properties.get("valid"),
                properties.get("hostname"),
                properties.get("action"),
            )
            score, created = (
                body.get("riskAnalysis", {}).get("score"),
                properties.get("createTime"),
            )
        if (
            valid is not True
            or not isinstance(host, str)
            or host.lower().rstrip(".") not in config.hostnames
            or action != ACTION
        ):
            raise HTTPException(403, denied)
        if (
            type(score) not in (int, float)
            or not config.min_score <= score <= 1
            or not isinstance(created, str)
        ):
            raise HTTPException(403, denied)
        issued = datetime.fromisoformat(created.replace("Z", "+00:00"))
        if issued.tzinfo is None or not timedelta(seconds=-5) <= datetime.now(
            UTC
        ) - issued <= timedelta(minutes=2):
            raise HTTPException(403, denied)
    except (httpx.HTTPError, ValueError, TypeError, AttributeError, OverflowError):
        raise HTTPException(
            503, "Chat verification temporarily unavailable. Try again."
        ) from None
