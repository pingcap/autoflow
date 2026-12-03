from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlmodel import Session, create_engine, select

from app.api.admin_routes.evaluation import evaluation_dataset as datasets
from app.api.admin_routes.evaluation import evaluation_task as tasks
from app.api.admin_routes.evaluation.models import (
    CreateEvaluationTask,
    ModifyEvaluationDatasetItem,
    ParamsWithKeyword,
    UpdateEvaluationDataset,
)
from app.api.admin_routes.evaluation.tools import must_get_owned_evaluation
from app.models import (
    EvaluationDataset,
    EvaluationDatasetItem,
    EvaluationStatus,
    EvaluationTask,
    EvaluationTaskItem,
    User,
)


@pytest.fixture
def accounts():
    engine = create_engine("sqlite://")
    tables = [
        User,
        EvaluationDataset,
        EvaluationDatasetItem,
        EvaluationTask,
        EvaluationTaskItem,
    ]
    with engine.begin() as conn:
        for table in tables:
            table.__table__.create(conn)
    owners = [SimpleNamespace(id=uuid4()), SimpleNamespace(id=uuid4())]
    with Session(engine) as session:
        for n, owner in enumerate(owners, 1):
            session.add(
                User(
                    id=owner.id,
                    email=f"operator{n}@example.test",
                    hashed_password="fixture",
                    is_superuser=True,
                )
            )
        session.commit()
        for n, owner in enumerate([*owners, None], 1):
            uid = owner.id if owner else None
            session.add(EvaluationDataset(id=n, name=f"dataset {n}", user_id=uid))
            session.add(
                EvaluationTask(id=n, name=f"task {n}", user_id=uid, dataset_id=n)
            )
        session.commit()
        for n in range(1, 4):
            session.add(
                EvaluationDatasetItem(
                    id=n,
                    evaluation_dataset_id=n,
                    query=f"query {n}",
                    reference="reference",
                )
            )
            session.add(
                EvaluationTaskItem(
                    id=n,
                    evaluation_task_id=n,
                    query=f"query {n}",
                    reference="reference",
                    chat_engine="default",
                    status=EvaluationStatus.NOT_START,
                )
            )
        session.commit()
        yield session, owners
    engine.dispose()


def test_item_page_serializes_historical_errors_without_their_contents(accounts):
    from app.models.evaluation_task import EVALUATION_FAILURE

    session, (owner, _) = accounts
    item = session.get(EvaluationTaskItem, 1)
    original = "historic diagnostic recorded for a synthetic test"
    item.error_msg = original
    item.status = EvaluationStatus.ERROR
    session.commit()
    page = tasks.list_evaluation_task_items(1, session, owner, ParamsWithKeyword())
    assert page.model_dump(mode="json")["items"][0]["error_msg"] == EVALUATION_FAILURE
    assert original not in page.model_dump_json()
    assert session.get(EvaluationTaskItem, 1).error_msg == original
    item.error_msg = None
    assert item.model_dump(mode="json")["error_msg"] is None


def test_lists_and_item_lookup_use_the_same_owner_scope(accounts):
    session, owners = accounts
    for n, owner in enumerate(owners, 1):
        page = ParamsWithKeyword(keyword="dataset")
        ds = datasets.list_evaluation_dataset(session, owner, page)
        assert (ds.total, [d.id for d in ds.items]) == (1, [n])
        page = ParamsWithKeyword(keyword="task")
        ts = tasks.list_evaluation_task(session, owner, page)
        assert (ts.total, [t.id for t in ts.items]) == (1, [n])
        assert (
            tasks.get_evaluation_task_summary(n, session, owner).summary.not_start == 1
        )
        assert (
            datasets.get_evaluation_dataset_item(session, owner, n).query
            == f"query {n}"
        )
        for model in (EvaluationDataset, EvaluationDatasetItem, EvaluationTask):
            with pytest.raises(HTTPException) as error:
                must_get_owned_evaluation(session, model, 3, owner.id)
            assert error.value.status_code == 404


def test_moving_an_item_checks_both_parent_datasets_before_editing(accounts):
    session, (owner, other) = accounts
    payload = ModifyEvaluationDatasetItem(
        query="updated",
        reference="ref",
        retrieved_contexts=[],
        extra={},
        evaluation_dataset_id=2,
    )
    with pytest.raises(HTTPException) as error:
        datasets.update_evaluation_dataset_item(1, payload, session, owner)
    assert error.value.status_code == 404
    original = datasets.get_evaluation_dataset_item(session, owner, 1)
    assert (original.evaluation_dataset_id, original.query) == (1, "query 1")
    with pytest.raises(HTTPException) as error:
        datasets.update_evaluation_dataset_item(1, payload, session, other)
    assert error.value.status_code == 404
    destination = EvaluationDataset(name="second dataset", user_id=owner.id)
    session.add(destination)
    session.commit()
    payload.evaluation_dataset_id = destination.id
    moved = datasets.update_evaluation_dataset_item(1, payload, session, owner)
    assert (moved.evaluation_dataset_id, moved.query) == (destination.id, "updated")


def test_owner_can_run_a_subset_without_detaching_source_items(accounts, monkeypatch):
    session, (owner, _) = accounts
    session.add(
        EvaluationDatasetItem(
            evaluation_dataset_id=1, query="second", reference="other"
        )
    )
    session.commit()
    queue = Mock()
    monkeypatch.setattr(tasks.add_evaluation_task, "delay", queue)
    created = tasks.create_evaluation_task(
        CreateEvaluationTask(name="subset", evaluation_dataset_id=1, run_size=1),
        session,
        owner,
    )
    assert created.user_id == owner.id
    assert len(created.evaluation_task_items) == 1
    assert (
        len(
            session.exec(
                select(EvaluationDatasetItem.id).where(
                    EvaluationDatasetItem.evaluation_dataset_id == 1
                )
            ).all()
        )
        == 2
    )
    queue.assert_called_once_with(created.id)
    assert tasks.cancel_evaluation_task(created.id, session, owner)
    page = tasks.list_evaluation_task_items(
        created.id, session, owner, ParamsWithKeyword()
    )
    assert [item.status for item in page.items] == [EvaluationStatus.CANCEL]


def test_dataset_owner_can_rename_and_delete_their_own_item(accounts):
    session, (owner, _) = accounts
    updated = datasets.update_evaluation_dataset(
        1, UpdateEvaluationDataset(name="my dataset"), session, owner
    )
    assert updated.name == "my dataset"
    assert datasets.delete_evaluation_dataset_item(1, session, owner)
    assert (
        datasets.list_evaluation_dataset_item(
            session, owner, 1, ParamsWithKeyword()
        ).total
        == 0
    )
    assert datasets.delete_evaluation_dataset(1, session, owner)
