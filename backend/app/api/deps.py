from typing import Annotated
from fastapi import Depends
from sqlmodel import Session
from sqlmodel.ext.asyncio.session import AsyncSession

from app.core.db import get_db_session, get_db_async_session
from app.models import User
from app.auth.users import (
    current_user,
    require_admin_role,
    current_superuser,
    retrieval_user,
    optional_current_user,
    model_operator,
    knowledge_base_operator,
    usage_analyst,
)


SessionDep = Annotated[Session, Depends(get_db_session)]
AsyncSessionDep = Annotated[AsyncSession, Depends(get_db_async_session)]

# Dependency for current user, it will return None if user is not authenticated
OptionalUserDep = Annotated[User | None, Depends(optional_current_user)]

# Dependencies for current user and superuser, it will return 401 if user is not authenticated
CurrentUserDep = Annotated[User, Depends(current_user)]
CurrentSuperuserDep = Annotated[User, Depends(current_superuser)]
RetrievalUserDep = Annotated[User, Depends(retrieval_user)]

KnowledgeBaseOperatorDep = Annotated[User, Depends(knowledge_base_operator)]
ModelOperatorDep = Annotated[User, Depends(model_operator)]
UsageAnalystDep = Annotated[User, Depends(usage_analyst)]

AdminSessionDep = Annotated[User, Depends(require_admin_role())]
