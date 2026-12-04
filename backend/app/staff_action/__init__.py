from sqlmodel import Session

from app.security.audit import make_audit_record


def create_staff_action_log(
    session: Session,
    action,
    target_type,
    target_id,
    before,
    after,
    commit=True,
    *,
    knowledge_base_id=None,
    actor_id=None,
):
    fields = {
        key
        for key in set(before) | set(after)
        if key not in before or key not in after or before[key] != after[key]
    }
    staff_action_log = make_audit_record(
        action, target_type, target_id, fields, knowledge_base_id
    )
    if actor_id is not None:
        staff_action_log.actor_id = str(actor_id)
        if staff_action_log.actor_type == "system":
            staff_action_log.actor_type = "user"
    session.add(staff_action_log)
    if commit:
        session.commit()
    return staff_action_log


def record_admin_change(
    session, action, table, target_id, actor_id, fields, *, setting=None
):
    record = make_audit_record(action, table, target_id, fields)
    if actor_id is not None:
        record.actor_id = str(actor_id)
        if record.actor_type == "system":
            record.actor_type = "user"
    record.after = {"actor_id": record.actor_id}
    if setting is None:
        record.after["fields"] = record.changed_fields
    else:
        record.after["setting"] = setting
    session.add(record)
    return record
