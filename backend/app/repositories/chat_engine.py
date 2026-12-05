from typing import Optional
from uuid import UUID
from datetime import datetime, UTC

from sqlalchemy import func
from sqlmodel import select, Session, update
from app.exceptions import ChatEngineNotFound
from fastapi_pagination import Params, Page
from fastapi_pagination.ext.sqlmodel import paginate
from sqlalchemy.orm.attributes import flag_modified

from fastapi import HTTPException
from pydantic import ValidationError
from app.models.chat_engine import (
    ChatEngine,
    ChatEngineOptionsPatch,
    ChatEngineUpdate,
    KnowledgeBaseOption,
)
from app.repositories.knowledge_base import knowledge_base_repo
from app.repositories.base_repo import BaseRepo
from app.staff_action import record_admin_change
from app.security.verification_credentials import (
    SEALED_TOKEN,
    TOKEN,
    URL,
    VerificationCredentialError,
    open_options,
    seal_options,
    stored_options,
)


def verification_options(
    stored: dict, incoming: dict, patch: ChatEngineOptionsPatch | None = None
):
    # PUT replaces ordinary options. PATCH changes only the submitted option groups.
    if SEALED_TOKEN in incoming:
        raise HTTPException(
            422, "Supply a verification token through the write-only field."
        )
    result = {**stored, **incoming} if patch else dict(incoming)
    result.pop("post_verification_token_configured", None)
    url_key, token_key = URL, TOKEN
    previous_url, previous_token = stored.get(url_key), stored.get(token_key)
    if patch and (token_key in incoming or url_key in incoming):
        if (patch.expected_verification_url or "") != (previous_url or ""):
            raise HTTPException(
                409, "Verification settings changed. Reload before saving."
            )
    token = incoming.get(token_key)
    if token is not None and not isinstance(token, str):
        raise HTTPException(422, "The verification token must be a string.")
    # An omitted token keeps its saved destination. An explicit empty string removes it.
    if previous_token and url_key not in incoming:
        result[url_key] = previous_url
    url = result.get(url_key)
    if url is not None and not isinstance(url, str):
        raise HTTPException(422, "The verification service URL must be a string.")
    if previous_token and url != previous_url and token in (None, previous_token):
        raise HTTPException(
            409, "Replace or remove the saved token when changing the verification URL."
        )
    token = previous_token if token is None else token
    if token and not url and (token != previous_token or url != previous_url):
        raise HTTPException(
            422, "Set the verification service URL before saving a token."
        )
    result.pop(token_key, None)
    if token:
        result[token_key] = token
    return result


class ChatEngineRepo(BaseRepo):
    model_cls = ChatEngine

    def verification_destination(
        self, session: Session, engine_id: int, url: str, *, had_token: bool
    ):
        # A long-running chat can hold an older TiDB transaction snapshot.
        with Session(session.get_bind()) as reader:
            raw = reader.exec(
                select(ChatEngine.engine_options).where(
                    ChatEngine.id == engine_id, ChatEngine.deleted_at.is_(None)
                )
            ).first()
        if raw is None:
            return None
        options = stored_options(raw)
        if options.get(URL) != url:
            return None
        credential = open_options(engine_id, options).get(TOKEN)
        if had_token and not credential:
            return None
        return url, credential

    def get(
        self, session: Session, id: int, need_public: bool = False
    ) -> Optional[ChatEngine]:
        query = select(ChatEngine).where(
            ChatEngine.id == id, ChatEngine.deleted_at == None
        )
        if need_public:
            query = query.where(ChatEngine.is_public == True)
        return session.exec(query).first()

    def must_get(
        self, session: Session, id: int, need_public: bool = False
    ) -> ChatEngine:
        chat_engine = self.get(session, id, need_public)
        if chat_engine is None:
            raise ChatEngineNotFound(id)
        return chat_engine

    def paginate(
        self,
        session: Session,
        params: Params | None = Params(),
        need_public: bool = False,
    ) -> Page[ChatEngine]:
        query = select(ChatEngine).where(ChatEngine.deleted_at == None)
        if need_public:
            query = query.where(ChatEngine.is_public == True)
        # Make sure the default engine is always on top
        query = query.order_by(ChatEngine.is_default.desc(), ChatEngine.name)
        return paginate(session, query, params)

    def get_default_engine(
        self, session: Session, need_public: bool = False
    ) -> Optional[ChatEngine]:
        query = select(ChatEngine).where(
            ChatEngine.is_default == True, ChatEngine.deleted_at == None
        )
        if need_public:
            query = query.where(ChatEngine.is_public == True)
        return session.exec(query).first()

    def has_default(self, session: Session) -> bool:
        return (
            session.scalar(
                select(func.count(ChatEngine.id)).where(
                    ChatEngine.is_default == True, ChatEngine.deleted_at == None
                )
            )
            > 0
        )

    def get_engine_by_name(
        self, session: Session, name: str, need_public: bool = False
    ) -> Optional[ChatEngine]:
        query = select(ChatEngine).where(
            ChatEngine.name == name, ChatEngine.deleted_at == None
        )
        if need_public:
            query = query.where(ChatEngine.is_public == True)
        return session.exec(query).first()

    def lock_linked_knowledge_bases(self, session: Session, options: dict | None):
        if not options or options.get("knowledge_base") is None:
            return
        try:
            links = KnowledgeBaseOption.model_validate(options["knowledge_base"])
        except ValidationError as exc:
            raise HTTPException(
                status_code=422, detail="Invalid knowledge base links"
            ) from exc
        knowledge_base_repo.lock_active_ids(session, links.ids())

    def _commit_change(
        self,
        session: Session,
        engine: ChatEngine,
        actor_id: UUID | None,
        action: str,
        fields: set[str],
    ) -> ChatEngine:
        session.flush()
        record_admin_change(
            session, action, engine.__tablename__, engine.id, actor_id, fields
        )
        session.commit()
        session.refresh(engine)
        return engine

    def create(
        self, session: Session, obj: ChatEngine, *, actor_id: UUID | None = None
    ):
        changed_fields = obj.model_fields_set & ChatEngineUpdate.model_fields.keys()
        options = _validate_options(verification_options({}, obj.engine_options or {}))
        # The first INSERT assigns the engine ID used as authenticated context.
        # Keep the token out of that INSERT and its SQL parameters.
        token = options.pop(TOKEN, None)
        obj.engine_options = options
        self.lock_linked_knowledge_bases(session, obj.engine_options)
        if obj.is_default:
            session.exec(
                update(ChatEngine)
                .where(ChatEngine.id != obj.id)
                .values(is_default=False)
            )
        session.add(obj)
        if token:
            session.flush()
            try:
                obj.engine_options = seal_options(obj.id, {**options, TOKEN: token})
            except VerificationCredentialError as exc:
                session.rollback()
                raise HTTPException(422, str(exc)) from None
        return self._commit_change(
            session,
            obj,
            actor_id,
            "create_chat_engine",
            changed_fields,
        )

    def update(
        self,
        session: Session,
        chat_engine: ChatEngine,
        chat_engine_update: ChatEngineUpdate,
        *,
        actor_id: UUID | None = None,
        options_patch: ChatEngineOptionsPatch | None = None,
    ) -> ChatEngine:
        changes = chat_engine_update.model_dump(exclude_unset=True)
        if "engine_options" in changes:
            # Use the current options even if this session loaded the engine before a rotation.
            query = (
                select(ChatEngine)
                .where(
                    ChatEngine.id == chat_engine.id,
                    ChatEngine.deleted_at.is_(None),
                )
                .with_for_update()
                .execution_options(populate_existing=True)
            )
            current = session.exec(query).first()
            if current is None:
                raise ChatEngineNotFound(chat_engine.id)
            chat_engine = current
            incoming = changes["engine_options"] or {}
            self.lock_linked_knowledge_bases(session, incoming)
            try:
                stored = stored_options(current.engine_options)
                if stored.get(TOKEN) and incoming.get(TOKEN) is None:
                    raise VerificationCredentialError(
                        "Migrate, replace or remove the legacy verification token before editing options"
                    )
                if incoming.get(TOKEN) == "" and (
                    SEALED_TOKEN in stored or stored.get(TOKEN)
                ):
                    # Explicit removal also works when an old data key is unavailable.
                    previous = {
                        k: v
                        for k, v in stored.items()
                        if k not in (TOKEN, SEALED_TOKEN)
                    }
                    if URL not in incoming:
                        incoming = {**incoming, URL: previous.get(URL)}
                else:
                    previous = open_options(current.id, stored, allow_legacy=True)
                validated = _validate_options(
                    verification_options(previous, incoming, options_patch)
                )
                if (
                    stored.get(SEALED_TOKEN)
                    and validated.get(TOKEN)
                    and (validated[TOKEN], validated.get(URL))
                    == (previous.get(TOKEN), previous.get(URL))
                ):
                    validated.pop(TOKEN)
                    validated[SEALED_TOKEN] = stored[SEALED_TOKEN]
                    changes["engine_options"] = validated
                else:
                    changes["engine_options"] = seal_options(current.id, validated)
            except VerificationCredentialError as exc:
                raise HTTPException(409, str(exc)) from None
        set_default = chat_engine_update.is_default
        for field, value in changes.items():
            setattr(chat_engine, field, value)
            flag_modified(chat_engine, field)

        if set_default:
            session.exec(
                update(ChatEngine)
                .where(ChatEngine.id != chat_engine.id)
                .values(is_default=False)
            )
        return self._commit_change(
            session,
            chat_engine,
            actor_id,
            "update_chat_engine",
            chat_engine_update.model_fields_set & ChatEngineUpdate.model_fields.keys(),
        )

    def delete(
        self, session: Session, chat_engine: ChatEngine, *, actor_id: UUID | None = None
    ) -> ChatEngine:
        chat_engine.deleted_at = datetime.now(UTC)
        return self._commit_change(
            session, chat_engine, actor_id, "delete_chat_engine", {"deleted_at"}
        )


chat_engine_repo = ChatEngineRepo()


def _validate_options(options):
    from app.rag.chat.config import ChatEngineConfig

    try:
        return ChatEngineConfig.model_validate(options or {}).model_dump()
    except ValidationError:
        raise HTTPException(
            400, "Invalid chat-engine configuration or unsafe prompt template"
        ) from None
