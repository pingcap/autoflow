from datetime import date
from pydantic import BaseModel
from fastapi import APIRouter, Response
from app.api.deps import UsageAnalystDep, SessionDep
from app.repositories import chat_repo


router = APIRouter()


class DateRangeStats(BaseModel):
    start_date: date
    end_date: date


class ChatStats(DateRangeStats):
    values: list


@router.get("/admin/stats/trend/chat-user")
def chat_count_trend(
    user: UsageAnalystDep,
    session: SessionDep,
    response: Response,
    start_date: date,
    end_date: date,
) -> ChatStats:
    response.headers["Cache-Control"] = "private, no-store"
    stats = chat_repo.chat_trend_by_user(session, start_date, end_date)
    return ChatStats(start_date=start_date, end_date=end_date, values=stats)


@router.get("/admin/stats/trend/chat-origin")
def chat_origin_trend(
    user: UsageAnalystDep,
    session: SessionDep,
    response: Response,
    start_date: date,
    end_date: date,
) -> ChatStats:
    response.headers["Cache-Control"] = "private, no-store"
    stats = chat_repo.chat_trend_by_origin(session, start_date, end_date)
    return ChatStats(start_date=start_date, end_date=end_date, values=stats)
