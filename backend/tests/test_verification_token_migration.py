import json
import os
from datetime import datetime
from uuid import uuid4

import pytest
from sqlmodel import Session, select, create_engine

from app.models import Chat, ChatEngine
from app.rag.chat.config import ChatEngineConfig
from app.security.verification_credentials import (
    TOKEN,
    URL,
    SEALED_TOKEN,
    VerificationCredentialError,
    open_options,
    seal_options,
)
from migrate_verification_tokens import migrate_verification


@pytest.fixture
def database():
    db = create_engine("sqlite://")
    ChatEngine.__table__.create(db)
    Chat.__table__.create(db)
    yield db
    db.dispose()


def test_dry_run_migration_rotation_and_snapshot_cleanup(database):
    old, new = os.urandom(32), os.urandom(32)
    secret = uuid4().hex
    options = {
        URL: "https://verify.example.test/one",
        TOKEN: secret,
        "hide_sources": True,
    }
    with Session(database) as db:
        engine = ChatEngine(
            name="Legacy credential", engine_options=options, deleted_at=datetime.now()
        )
        db.add(engine)
        db.flush()
        engine_id = engine.id
        ids = [uuid4(), uuid4()]
        for chat_id, snapshot in zip(ids, [options, json.dumps(options)]):
            db.add(
                Chat(
                    id=chat_id,
                    title="Example",
                    engine_id=engine_id,
                    engine_options=snapshot,
                )
            )
        db.commit()

        def read():
            return db.exec(
                select(ChatEngine.engine_options).where(ChatEngine.id == engine_id)
            ).one()

        counts = migrate_verification(db, old)
        assert counts["needs_migration"] == 1 and counts["snapshots_to_clean"] == 2
        assert read() == options
        assert migrate_verification(db, old, apply=True)["snapshots_cleaned"] == 2
        db.commit()
        stored = read()
        assert TOKEN not in stored and secret not in json.dumps(stored)
        assert open_options(engine_id, stored, key=old) == options
        for ident, encoded in zip(ids, [False, True]):
            value = db.exec(select(Chat.engine_options).where(Chat.id == ident)).one()
            assert isinstance(value, str) is encoded
            assert (json.loads(value) if encoded else value) == {
                URL: options[URL],
                "hide_sources": True,
            }
        assert migrate_verification(db, old)["needs_migration"] == 0
        assert (
            migrate_verification(db, new, previous_key=old, apply=True)["migrated"] == 1
        )
        db.commit()
        assert open_options(engine_id, read(), key=new) == options
        with pytest.raises(VerificationCredentialError):
            open_options(engine_id, read(), key=old)
        assert migrate_verification(db, new)["snapshots_to_clean"] == 0


def test_invalid_later_row_rolls_back_and_tokens_are_bound_to_their_engine_and_url(
    database,
):
    key = os.urandom(32)
    options = {TOKEN: uuid4().hex, URL: "https://verify.example.test/a"}
    sealed = seal_options(9, options, key=key)
    for ident, changed in [
        (10, sealed),
        (9, {**sealed, URL: "https://verify.example.test/b"}),
    ]:
        with pytest.raises(VerificationCredentialError):
            open_options(ident, changed, key=key)
    with Session(database) as db:
        db.add(ChatEngine(id=-9, name="Legacy", engine_options=options))
        db.add(ChatEngine(id=10, name="Invalid", engine_options=sealed))
        db.commit()
        with pytest.raises(VerificationCredentialError), db.begin():
            migrate_verification(db, key, apply=True)
        assert (
            db.exec(select(ChatEngine.engine_options).where(ChatEngine.id == -9)).one()
            == options
        )
        invalid = db.get(ChatEngine, 10)
        config = ChatEngineConfig.from_engine(invalid, need_public=False)
        assert (
            config.post_verification_url is None
            and config.post_verification_token is None
        )
        assert SEALED_TOKEN not in config.screenshot()
