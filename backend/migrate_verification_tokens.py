"""Migrate current verifier tokens and remove unused copies from chat snapshots."""

import json

from sqlmodel import select, update

from app.models import Chat, ChatEngine
from app.security.verification_credentials import (
    SEALED_TOKEN,
    TOKEN,
    VerificationCredentialError,
    open_options,
    seal_options,
)


def _rows(session, model):
    last_id = None
    while True:
        query = select(model.id, model.engine_options).order_by(model.id).limit(128)
        if last_id is not None:
            query = query.where(model.id > last_id)
        rows = session.exec(query).all()
        if not rows:
            break
        yield from rows
        last_id = rows[-1][0]


def _options(raw):
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            if TOKEN in raw or SEALED_TOKEN in raw:
                raise ValueError(
                    "Unreadable verification options require review"
                ) from None
    return raw


def _replace(session, model, row_id, original, replacement):
    query = select(model.engine_options).where(model.id == row_id).with_for_update()
    if session.exec(query).one() != original:
        raise ValueError("Verification settings changed during migration")
    session.exec(
        update(model)
        .where(model.id == row_id)
        .values(
            engine_options=replacement,
            updated_at=model.updated_at,
        )
    )


def migrate_verification(session, current_key, *, previous_key=None, apply=False):
    counts = {
        "checked": 0,
        "needs_migration": 0,
        "migrated": 0,
        "snapshots_to_clean": 0,
        "snapshots_cleaned": 0,
    }
    for row_id, raw in _rows(session, ChatEngine):
        options = _options(raw)
        if not isinstance(options, dict) or not (
            options.get(TOKEN) or SEALED_TOKEN in options
        ):
            continue
        counts["checked"] += 1
        try:
            plain = open_options(row_id, options, key=current_key, allow_legacy=True)
            if SEALED_TOKEN in options and isinstance(raw, dict):
                continue
        except VerificationCredentialError:
            if previous_key is None:
                raise
            plain = open_options(row_id, options, key=previous_key)
        sealed = seal_options(row_id, plain, key=current_key)
        if open_options(row_id, sealed, key=current_key).get(TOKEN) != plain.get(TOKEN):
            raise ValueError("Verification credential validation failed")
        counts["needs_migration"] += 1
        if apply:
            _replace(session, ChatEngine, row_id, raw, sealed)
            counts["migrated"] += 1

    for row_id, raw in _rows(session, Chat):
        options = _options(raw)
        if not isinstance(options, dict) or not (
            {TOKEN, SEALED_TOKEN} & options.keys()
        ):
            continue
        counts["snapshots_to_clean"] += 1
        if apply:
            cleaned = {
                k: v for k, v in options.items() if k not in (TOKEN, SEALED_TOKEN)
            }
            _replace(
                session,
                Chat,
                row_id,
                raw,
                json.dumps(cleaned) if isinstance(raw, str) else cleaned,
            )
            counts["snapshots_cleaned"] += 1
    return counts
