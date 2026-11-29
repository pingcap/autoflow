import logging
from copy import copy
from logging.config import dictConfig

from app.core.config import settings

logger = logging.getLogger("api_server")

_TRANSPORT_LOGGERS = (
    "httpx",
    "httpcore",
    "urllib3",
    "openai",
    "botocore",
    "boto3",
    "sqlalchemy.engine",
    "sqlalchemy.pool",
    "uvicorn.error",
)
_HTTP_METHODS = {
    "GET",
    "HEAD",
    "POST",
    "PUT",
    "PATCH",
    "DELETE",
    "OPTIONS",
    "CONNECT",
    "TRACE",
}


class RequestDiagnosticFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        # Access records include client addresses and query strings. Driver
        # diagnostics can contain request bodies, bound SQL values or headers.
        if record.name == "uvicorn.access":
            method, status = "HTTP", "unknown"
            if isinstance(record.args, tuple) and len(record.args) == 5:
                _, candidate_method, _, _, candidate_status = record.args
                if (
                    isinstance(candidate_method, str)
                    and candidate_method in _HTTP_METHODS
                ):
                    method = candidate_method
                if type(candidate_status) is int and 100 <= candidate_status <= 599:
                    status = str(candidate_status)
            message = f"{method} status={status}"
        elif record.exc_info or record.exc_text or record.stack_info:
            message = "Operation failed"
            if isinstance(record.exc_info, tuple):
                error = record.exc_info[1]
                for kind in (
                    TimeoutError,
                    ConnectionError,
                    ValueError,
                    TypeError,
                    LookupError,
                    OSError,
                ):
                    if isinstance(error, kind):
                        message += f" ({kind.__name__})"
                        break
        elif any(
            record.name == name or record.name.startswith(name + ".")
            for name in _TRANSPORT_LOGGERS
        ):
            message = "Transport diagnostic"
        else:
            return super().format(record)

        safe = copy(record)
        safe.msg, safe.args = message, ()
        safe.exc_info = safe.exc_text = safe.stack_info = None
        return super().format(safe)


_FORMAT = "%(asctime)s - %(name)s:%(lineno)d - %(levelname)s - %(message)s"


def protect_server_logs():
    # Uvicorn can replace its own handlers after the application was imported.
    for name in ("uvicorn", "uvicorn.access", "uvicorn.error"):
        for handler in logging.getLogger(name).handlers:
            if isinstance(handler, logging.StreamHandler):
                handler.setFormatter(RequestDiagnosticFormatter(_FORMAT))


def configure_logging(level=None):
    dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "security": {"()": "app.security.audit.SecurityEventFormatter"},
                "default": {
                    "()": RequestDiagnosticFormatter,
                    "format": _FORMAT,
                },
            },
            "handlers": {
                "security": {"class": "logging.StreamHandler", "formatter": "security"},
                "console": {"class": "logging.StreamHandler", "formatter": "default"},
            },
            "root": {
                "level": settings.LOG_LEVEL if level is None else level,
                "handlers": ["console"],
            },
            "loggers": {
                "security.audit": {
                    "level": "INFO",
                    "handlers": ["security"],
                    "propagate": False,
                },
                "uvicorn.error": {
                    "level": "ERROR",
                    "handlers": ["console"],
                    "propagate": False,
                },
                "uvicorn.access": {
                    "level": "INFO",
                    "handlers": ["console"],
                    "propagate": False,
                },
                "sqlalchemy.engine": {
                    "level": settings.SQLALCHEMY_LOG_LEVEL,
                    "handlers": ["console"],
                    "propagate": False,
                },
            },
        }
    )


configure_logging()
