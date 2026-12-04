from uuid import UUID

from sqlmodel import Session, select, update

from app.models import ApiKey, StaffActionLog
from app.security.audit import make_audit_record


def key_event(
    action: str,
    key_id: int,
    owner_id: UUID,
    *,
    source: str,
    request_id: UUID | None = None,
    issued_key: ApiKey | None = None,
) -> StaffActionLog:
    # Descriptions, display hints and digests are all omitted. The row ID
    # identifies the key for its entire lifetime without identifying its secret.
    details = {"owner_id": str(owner_id), "source": source}
    fields = ["is_active"]
    if issued_key is not None:
        fields = ["scopes", "knowledge_base_ids", "chat_engine_ids", "expires_at"]
        details.update(
            account_credential_version=issued_key.auth_version,
            permission_mode="scoped",
            scopes=issued_key.scopes,
            knowledge_base_ids=issued_key.knowledge_base_ids,
            chat_engine_ids=issued_key.chat_engine_ids,
            expires_at=issued_key.expires_at.isoformat(),
        )
    record = make_audit_record(action, "api_keys", key_id, fields)
    if request_id is not None:
        record.actor_id = str(owner_id)
        record.actor_type = "user"
        record.request_id = str(request_id)
        details.update(actor_id=str(owner_id), request_id=str(request_id))
    record.after = details
    return record


def revoke_account_keys(session: Session, owner_id: UUID) -> None:
    # The caller has already changed and locked the account's credential
    # version. Version checks also invalidate keys minted by an older request.
    last_id = None
    while True:
        query = select(ApiKey.id).where(
            ApiKey.user_id == owner_id, ApiKey.is_active.is_(True)
        )
        if last_id is not None:
            query = query.where(ApiKey.id > last_id)
        ids = session.exec(query.order_by(ApiKey.id).limit(256).with_for_update()).all()
        if not ids:
            return
        session.exec(update(ApiKey).where(ApiKey.id.in_(ids)).values(is_active=False))
        session.add_all(
            [
                key_event(
                    "revoke_api_key",
                    key_id,
                    owner_id,
                    source="account_credentials_changed",
                )
                for key_id in ids
            ]
        )
        last_id = ids[-1]
