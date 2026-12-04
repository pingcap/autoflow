"""Authenticated storage for a chat engine's post-verification token."""

import base64
import hashlib
import json

from app.models.base import get_aes_key
from app.utils.aes import AESCipher

TOKEN = "post_verification_token"
SEALED_TOKEN = "post_verification_encrypted_token_v1"
URL = "post_verification_url"


class VerificationCredentialError(ValueError):
    pass


def stored_options(raw) -> dict:
    if raw is None:
        return {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (ValueError, RecursionError):
            raise VerificationCredentialError(
                "Invalid stored chat engine options"
            ) from None
    if not isinstance(raw, dict):
        raise VerificationCredentialError("Invalid stored chat engine options")
    return dict(raw)


def _cipher(engine_id: int, url: str | None, key: bytes | None):
    if type(engine_id) is not int or (url is not None and not isinstance(url, str)):
        raise VerificationCredentialError("Invalid stored verification configuration")
    destination = hashlib.sha256((url or "").encode()).hexdigest()
    return AESCipher(
        get_aes_key() if key is None else key,
        context=f"chat_engines.verification.v1:{engine_id}:{destination}",
    )


def open_options(
    engine_id: int, options: dict, *, key: bytes | None = None, allow_legacy=False
) -> dict:
    result = dict(options)
    if SEALED_TOKEN not in result:
        token = result.get(TOKEN)
        if token is not None and not isinstance(token, str):
            raise VerificationCredentialError("Invalid stored verification credential")
        if token and not allow_legacy:
            raise VerificationCredentialError(
                "Verification credential migration is required"
            )
        return result
    encoded = result.pop(SEALED_TOKEN)
    if result.get(TOKEN) or not isinstance(encoded, str) or not encoded:
        raise VerificationCredentialError("Invalid stored verification credential")
    try:
        result[TOKEN] = _cipher(engine_id, result.get(URL), key).decrypt(
            base64.b64decode(encoded, validate=True)
        )
    except (TypeError, ValueError):
        raise VerificationCredentialError(
            "Verification credential authentication failed"
        ) from None
    return result


def seal_options(engine_id: int, options: dict, *, key: bytes | None = None) -> dict:
    result = dict(options)
    token = result.pop(TOKEN, None)
    if SEALED_TOKEN in result or token is not None and not isinstance(token, str):
        raise VerificationCredentialError("Invalid verification credential")
    if token:
        try:
            ciphertext = _cipher(engine_id, result.get(URL), key).encrypt(token)
        except (TypeError, ValueError):
            raise VerificationCredentialError(
                "Unable to store the verification credential"
            ) from None
        result[SEALED_TOKEN] = base64.b64encode(ciphertext).decode("ascii")
    return result
