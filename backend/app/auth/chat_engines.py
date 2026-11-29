from app.models import User


def can_use_private_engines(user: User | None) -> bool:
    return bool(user and user.is_active and user.is_verified and user.is_superuser)
