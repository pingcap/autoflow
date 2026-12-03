from typing import TypeVar, Type
from uuid import UUID
from fastapi import status, HTTPException
from sqlmodel import SQLModel, Session, select

from app.models import EvaluationDataset, EvaluationDatasetItem

T = TypeVar("T", bound=SQLModel)


def must_get(
    session: Session, model: Type[T], item_id: int, *, lock: bool = False
) -> T:
    item = session.get(model, item_id, with_for_update=lock)
    if not item:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"{model.__name__} with ID {item_id} not found",
        )
    return item


def must_get_and_belong(
    session: Session, model: Type[T], item_id: int, user_id: UUID, *, lock: bool = False
) -> T:
    item = must_get(session, model, item_id, lock=lock)

    if not hasattr(item, "user_id"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{model.__name__} does not have a 'user_id' field",
        )

    if item.user_id != user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"{model.__name__} with ID {item_id} does not belong to user {user_id}",
        )

    return item


def owned_evaluations(model: Type[T], owner_id: UUID):
    if model is EvaluationDatasetItem:
        return (
            select(model)
            .join(
                EvaluationDataset, EvaluationDataset.id == model.evaluation_dataset_id
            )
            .where(EvaluationDataset.user_id == owner_id)
        )
    return select(model).where(model.user_id == owner_id)


def must_get_owned_evaluation(
    session: Session, model: Type[T], item_id: int, owner_id: UUID
) -> T:
    item = session.exec(
        owned_evaluations(model, owner_id).where(model.id == item_id)
    ).first()
    if item is None:
        raise HTTPException(
            status_code=404, detail=f"{model.__name__} with ID {item_id} not found"
        )
    return item
