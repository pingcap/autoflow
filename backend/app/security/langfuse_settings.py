"""The same deployment-owned Langfuse origins apply to settings, checks and traces."""

from dataclasses import dataclass, field

from sqlalchemy import String, cast
from sqlmodel import Session, select

from app.core.config import settings
from app.models import SiteSetting
from app.security.crawl_http import checked_url, origin

DEFAULT_HOST = "https://us.cloud.langfuse.com"
CLOUD_ORIGINS = {
    DEFAULT_HOST,
    "https://cloud.langfuse.com",
    "https://jp.cloud.langfuse.com",
    "https://hipaa.cloud.langfuse.com",
}


TRACING_SETTINGS = {"langfuse_host", "langfuse_public_key", "langfuse_secret_key"}
INVALID_HOST_NOTICE = "Tracing is disabled. Register this Langfuse origin in LANGFUSE_ALLOWED_ORIGINS or choose a supported Langfuse Cloud region."


def has_saved_secret(session: Session) -> bool:
    # A nonempty JSON string has at least one character between its quotes.
    # Only the row ID leaves the database.
    return (
        session.exec(
            select(SiteSetting.id).where(
                SiteSetting.name == "langfuse_secret_key",
                cast(SiteSetting.value, String).like('"_%"'),
            )
        ).first()
        is not None
    )


class LangfuseConfigurationError(ValueError):
    pass


def validate_host(value):
    try:
        url = checked_url(value)
        registered = CLOUD_ORIGINS | {
            origin(checked_url(item)) for item in settings.LANGFUSE_ALLOWED_ORIGINS
        }
        if not url.query and not url.fragment and origin(url) in registered:
            return str(url).rstrip("/")
    except ValueError:
        pass
    raise LangfuseConfigurationError(
        "Use a registered Langfuse origin without credentials, a query or a fragment"
    )


@dataclass(frozen=True)
class RuntimeConfiguration:
    host: str = DEFAULT_HOST
    public_key: str = field(default="", repr=False)
    secret_key: str = field(default="", repr=False)

    @property
    def enabled(self):
        return bool(self.public_key and self.secret_key)


def read_runtime_configuration(session: Session):
    # Read one committed version of the three settings before creating a client.
    names = ("langfuse_host", "langfuse_public_key", "langfuse_secret_key")
    with Session(session.get_bind()) as reader:
        values = dict(
            reader.exec(
                select(SiteSetting.name, SiteSetting.value).where(
                    SiteSetting.name.in_(names)
                )
            ).all()
        )
    public, secret = values.get(names[1]), values.get(names[2])
    if isinstance(public, str) and public and isinstance(secret, str) and secret:
        try:
            host = validate_host(values.get(names[0], DEFAULT_HOST))
        except LangfuseConfigurationError:
            return RuntimeConfiguration()
        return RuntimeConfiguration(host, public, secret)
    return RuntimeConfiguration()
