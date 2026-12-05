from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, create_engine, select

from app.api.admin_routes.embedding_model.models import (
    EmbeddingModelDetail,
    EmbeddingModelUpdate,
)
from app.api.admin_routes.embedding_model.routes import update_embedding_model
from app.api.admin_routes.llm.routes import update_llm
from app.api.admin_routes.reranker_model.routes import update_reranker_model
from app.core.config import settings
from app.models import (
    AdminLLM,
    AdminRerankerModel,
    EmbeddingModel,
    LLM,
    LLMUpdate,
    RerankerModel,
    StaffActionLog,
)
from app.models.reranker_model import RerankerModelUpdate


def endpoint_field(row):
    return "base_url" if isinstance(row, RerankerModel) else "api_base"


def model_view(row):
    schema = {
        LLM: AdminLLM,
        EmbeddingModel: EmbeddingModelDetail,
        RerankerModel: AdminRerankerModel,
    }
    return schema[type(row)].model_validate(row, from_attributes=True)


def expected_configuration(row):
    view = model_view(row)
    if view.withheld_config_revision:
        return {"expected_config_revision": view.withheld_config_revision}
    return {"expected_config": view.config}


@pytest.fixture(
    params=[
        (LLM, LLMUpdate, update_llm, "openai"),
        (EmbeddingModel, EmbeddingModelUpdate, update_embedding_model, "openai"),
        (RerankerModel, RerankerModelUpdate, update_reranker_model, "jina"),
    ],
    ids=["llm", "embedding", "reranker"],
)
def profile(request, monkeypatch):
    monkeypatch.setattr(
        settings,
        "PROVIDER_ALLOWED_ORIGINS",
        [
            "https://primary.example.test",
            "https://secondary.example.test",
            "https://secondary.example.test:8443",
            "http://local.example.test",
        ],
    )
    cls, dto, route, provider = request.param
    engine = create_engine("sqlite://")
    with engine.begin() as connection:
        cls.__table__.create(connection)
        StaffActionLog.__table__.create(connection)
    actor = SimpleNamespace(id=uuid4())
    extra = {"vector_dimension": 32} if cls is EmbeddingModel else {}
    with Session(engine, expire_on_commit=False) as db:
        row = cls(
            id=1,
            name="Example",
            model="fixture",
            provider=provider,
            **extra,
            config={
                "base_url"
                if cls is RerankerModel
                else "api_base": "https://primary.example.test/v1"
            },
            credentials="fixture-primary",
        )
        db.add(row)
        db.commit()
        yield db, row, actor, lambda **kwargs: route(db, actor, row.id, dto(**kwargs))
    engine.dispose()


@pytest.mark.parametrize(
    "config",
    [
        None,
        {},
        {"base_url": "https://secondary.example.test/v1"},
        {
            "base_url": "https://primary.example.test/v1",
            "client_options": {"profile": "other"},
        },
    ],
)
def test_connection_settings_require_paired_credentials(profile, config):
    db, row, _, save = profile
    with pytest.raises(HTTPException) as failure:
        if config and "base_url" in config:
            config = dict(config)
            config[endpoint_field(row)] = config.pop("base_url")
        save(name="New name", config=config)
    assert failure.value.status_code == 400
    db.refresh(row)
    assert row.name == "Example"
    assert row.config == {endpoint_field(row): "https://primary.example.test/v1"}
    assert row.credentials == "fixture-primary"
    assert db.exec(select(StaffActionLog)).all() == []


@pytest.mark.parametrize(
    "replacement", [None, "", "   ", {}, {"profile": "wrong-type"}]
)
def test_empty_or_wrong_type_does_not_confirm_a_move(profile, replacement):
    _, _, _, save = profile
    with pytest.raises(HTTPException) as failure:
        save(config={}, credentials=replacement)
    assert failure.value.status_code == 400


def test_tuning_and_metadata_preserve_existing_credentials(profile):
    db, row, actor, save = profile
    tuning = (
        {"temperature": 0.25}
        if isinstance(row, LLM)
        else {"num_workers": 2}
        if isinstance(row, EmbeddingModel)
        else {}
    )
    config = {**row.config, **tuning}
    previous = row.config
    assert save(config=config, name="Updated").name == "Updated"
    assert row.credentials == "fixture-primary"
    assert config.items() <= row.config.items()
    record = db.exec(select(StaffActionLog)).one()
    fields = ["config", "name"] if row.config != previous else ["name"]
    assert record.action == "update_model" and record.actor_id == str(actor.id)
    assert record.before == {} and record.after == {
        "actor_id": str(actor.id),
        "fields": fields,
    }
    assert record.changed_fields == fields
    save(config=row.config, name="Updated")
    assert len(db.exec(select(StaffActionLog)).all()) == 1


def test_rotate_and_move_are_a_single_audited_change(profile):
    db, row, actor, save = profile
    config = {endpoint_field(row): "https://secondary.example.test:8443/private-path"}
    save(config=config, credentials="fixture-secondary")
    assert config.items() <= row.config.items()
    assert row.credentials == "fixture-secondary"
    event = db.exec(select(StaffActionLog)).one()
    assert event.target_id == row.id and event.target_type == row.__tablename__
    assert event.before == {
        "origins": {endpoint_field(row): "https://primary.example.test"}
    }
    assert event.after == {
        "origins": {endpoint_field(row): "https://secondary.example.test:8443"}
    }
    assert event.actor_id == str(actor.id)
    assert event.changed_fields == ["config", "credentials"]


def test_stale_loaded_profile_is_compared_to_committed_connection(profile):
    db, row, _, save = profile
    original = row.config
    with Session(db.get_bind()) as other:
        latest = other.get(type(row), row.id)
        latest.config = {endpoint_field(row): "https://secondary.example.test/v1"}
        latest.credentials = "fixture-secondary"
        other.commit()
    with pytest.raises(HTTPException):
        save(config={**original, "temperature": 0.4})
    db.refresh(row)
    assert row.credentials == "fixture-secondary"
    assert row.config == {endpoint_field(row): "https://secondary.example.test/v1"}


def test_audit_failure_rolls_back_profile_update(profile):
    db, row, _, save = profile
    db.connection().exec_driver_sql(
        "CREATE TRIGGER reject_audit BEFORE INSERT ON staff_action_logs "
        "BEGIN SELECT RAISE(ABORT, 'audit unavailable'); END"
    )
    with pytest.raises(IntegrityError):
        save(config={}, credentials="replacement")
    db.rollback()
    assert row.credentials == "fixture-primary"
    assert row.config == {endpoint_field(row): "https://primary.example.test/v1"}


def test_dictionary_provider_replaces_the_entire_credential_object(profile):
    db, row, _, save = profile
    row.provider = "bedrock"
    row.credentials = {"profile": "old", "previous": "old"}
    db.commit()
    with pytest.raises(HTTPException):
        save(config={}, credentials="wrong type", **expected_configuration(row))
    replacement = {
        "aws_access_key_id": "fixture",
        "aws_secret_access_key": "fixture-key",
        "aws_region_name": "us-west-2",
    }
    save(config={}, credentials=replacement, **expected_configuration(row))
    assert row.credentials == replacement


def test_legacy_configuration_can_be_repaired_with_fresh_credentials(profile):
    db, row, _, save = profile
    row.config = []
    db.commit()
    with pytest.raises(HTTPException, match="configuration must be an object"):
        save(credentials="replacement")
    save(
        config={endpoint_field(row): "https://primary.example.test/v1"},
        credentials="replacement",
        expected_config=[],
    )
    assert (
        row.credentials == "replacement"
        and row.config[endpoint_field(row)] == "https://primary.example.test/v1"
    )


def test_keyless_models_can_change_connections_without_a_stored_secret(
    profile, monkeypatch
):
    db, row, _, save = profile
    row.provider = "vllm" if isinstance(row, RerankerModel) else "ollama"
    row.credentials = None
    db.commit()
    endpoint = "http://local.example.test"
    if isinstance(row, RerankerModel):
        endpoint = "https://secondary.example.test"
        with pytest.raises(HTTPException):
            save(config={"base_url": endpoint}, **expected_configuration(row))
        monkeypatch.setattr(settings, "RERANKER_ALLOWED_ORIGINS", [endpoint])
    save(config={"base_url": endpoint}, **expected_configuration(row))
    assert row.credentials is None


def test_credentialed_models_still_require_explicit_credentials_with_empty_storage(
    profile,
):
    db, row, _, save = profile
    row.credentials = None
    db.commit()
    with pytest.raises(HTTPException):
        save(config={"base_url": "https://secondary.example.test"})


def test_update_routes_share_the_existing_verified_admin_session_requirement():
    from typing import get_args, get_type_hints

    from app.api.deps import AdminSessionDep, ModelOperatorDep
    from app.api.routes.api_key import create_api_key

    for route in (
        update_llm,
        update_embedding_model,
        update_reranker_model,
    ):
        user = get_type_hints(route, include_extras=True)["user"]
        assert get_args(user)[1].dependency is get_args(ModelOperatorDep)[1].dependency
    admin = get_type_hints(create_api_key, include_extras=True)["user"]
    assert get_args(admin)[1].dependency is get_args(AdminSessionDep)[1].dependency


def test_rotation_from_a_stale_settings_screen_leaves_current_profile_intact(profile):
    db, row, _, save = profile
    old = row.config
    current = {endpoint_field(row): "https://secondary.example.test/v1"}
    save(config=current, credentials="fixture-secondary", expected_config=old)
    with pytest.raises(HTTPException) as failure:
        save(config=old, credentials="fixture-retry", expected_config=old)
    assert failure.value.status_code == 409
    db.refresh(row)
    assert current.items() <= row.config.items()
    assert row.credentials == "fixture-secondary"
    assert len(db.exec(select(StaffActionLog)).all()) == 1


@pytest.mark.parametrize(
    "legacy",
    [
        {"default_headers": {"x-profile": "private-fixture"}},
        {"additional_kwargs": {"stop": [{"label": "private-fixture"}]}},
        {"api_base": "https://example.test/v1?profile=private-fixture"},
        {"base_url": "https://example.test:private-fixture/v1"},
        {"base_url": "https://user:private-fixture@example.test/v1"},
        ["private-fixture"],
    ],
)
def test_legacy_config_can_be_replaced_without_disclosure(profile, legacy):
    db, row, _, save = profile
    row.config = legacy
    db.commit()
    view = model_view(row)
    revision = view.withheld_config_revision
    assert view.config is None and len(revision) == 64
    assert "private-fixture" not in view.model_dump_json()
    assert row.config == legacy
    for guard in (
        {},
        {"expected_config": legacy},
        {"expected_config_revision": "0" * 64},
    ):
        with pytest.raises(HTTPException) as failure:
            save(config={}, credentials="new-fixture", **guard)
        assert failure.value.status_code == 409
    assert row.config == legacy and db.exec(select(StaffActionLog)).all() == []
    save(config={}, credentials="new-fixture", expected_config_revision=revision)
    assert model_view(row).config == row.config
    assert model_view(row).withheld_config_revision is None
    with pytest.raises(HTTPException) as failure:
        save(config={}, credentials="stale-fixture", expected_config_revision=revision)
    assert failure.value.status_code == 409
    event = db.exec(select(StaffActionLog)).one()
    assert event.changed_fields == ["config", "credentials"]
    assert "private-fixture" not in str((event.before, event.after))
    assert row.credentials == "new-fixture"


def test_hidden_configuration_revision_is_scoped_to_current_row_and_settings(profile):
    db, row, _, save = profile
    from app.security.model_config_view import withheld_config_revision

    row.config = {"custom": "old-fixture"}
    db.commit()
    original = model_view(row)
    foreign = withheld_config_revision(
        original.config_kind, row.provider, row.id + 1, row.config
    )
    with Session(db.get_bind()) as other:
        latest = other.get(type(row), row.id)
        latest.config = {"custom": "newer-fixture"}
        other.commit()
    for revision in (foreign, original.withheld_config_revision):
        with pytest.raises(HTTPException) as failure:
            save(
                config={}, credentials="new-fixture", expected_config_revision=revision
            )
        assert failure.value.status_code == 409
    db.refresh(row)
    assert row.config == {"custom": "newer-fixture"}
    assert db.exec(select(StaffActionLog)).all() == []


def test_supported_generation_settings_remain_visible():
    row = LLM(
        id=1,
        name="Example",
        provider="openai",
        model="fixture",
        config={
            "temperature": 0.2,
            "max_tokens": 100,
            "additional_kwargs": {
                "stop": ["end"],
                "response_format": {"type": "json_object"},
            },
        },
    )
    view = model_view(row)
    assert view.config == row.config and view.withheld_config_revision is None


def test_rotating_credentials_cannot_reactivate_unsupported_private_sdk_options(
    profile,
):
    db, row, _, save = profile
    row.config = {"default_headers": {"X-Profile": "private-fixture"}}
    db.commit()
    before = model_view(row)
    with pytest.raises(HTTPException) as failure:
        save(
            credentials="new-fixture",
            expected_config_revision=before.withheld_config_revision,
        )
    assert failure.value.status_code == 400
    assert row.credentials == "fixture-primary"
    assert row.config == {"default_headers": {"X-Profile": "private-fixture"}}
    assert db.exec(select(StaffActionLog)).all() == []


@pytest.mark.parametrize(
    "profile", [(LLM, LLMUpdate, update_llm, "openai")], indirect=True, ids=["llm"]
)
def test_valid_private_generation_options_survive_credential_only_rotation(profile):
    db, row, _, save = profile
    original = {
        "additional_kwargs": {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "fixture"},
            }
        }
    }
    row.config = original
    db.commit()
    view = model_view(row)
    assert view.config is None and view.withheld_config_revision
    save(
        credentials="new-fixture",
        expected_config_revision=view.withheld_config_revision,
    )
    assert row.credentials == "new-fixture" and row.config == original
    assert model_view(row).config is None
