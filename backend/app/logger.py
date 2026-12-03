import logging
import re
from copy import copy
from logging.config import dictConfig
from socket import gethostname

from app.core.config import settings

logger = logging.getLogger("api_server")

PASSWORD_LOGIN_EVENT = "password_login status=%s account_ref=%s source_ref=%s"
_LOGIN_REF = re.compile(r"[0-9a-f]{64}")
_MODEL_TEST_ERRORS = frozenset(
    {
        "AuthenticationError",
        "PermissionDeniedError",
        "RateLimitError",
        "NotFoundError",
        "BadRequestError",
        "APIConnectionError",
        "APITimeoutError",
        "InternalServerError",
        "ProviderConfigurationError",
        "ValidationError",
    }
)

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

# Messages written by ordinary loggers can already contain rendered user text.
# Only reviewed events may emit their message or arguments on the console.
_FIXED_EVENTS = frozenset(
    {
        "Deleted orphaned entities successfully.",
        "Entities or relationships are empty, skip saving to the database",
        "Evaluation answer unavailable",
        "Getting settings from the database.",
        "Getting the last updated_at timestamp from the database.",
        "Initializing an existing chat",
        "Looking up a cached question",
        "Looking up cached responses by goal",
        "Parsed the response format",
        "Post verification failed",
        "Requesting an external chat answer",
        "Saved evaluation results",
        "User registration rejected: duplicate account",
    }
)
_COUNT_EVENTS = {
    "Evaluation attempt %d of %d failed": 2,
    "Found %d cached messages": 1,
    "Found %d cached responses": 1,
    "Found %d results": 1,
}
_EVENT_LABELS = {
    "Chat processing failed (%s)": "Chat processing failed",
    "Completed evaluation item #%s": "Completed evaluation item",
    "Crawl failed or was blocked for datasource %s": "Crawl failed or was blocked",
    "Evaluation failed for item #%s": "Evaluation failed",
    "Failed to update password for user %s": "Password update failed",
    "Goal cache lookup failed (%s)": "Goal cache lookup failed",
    "Goal format parsing failed (%s)": "Goal format parsing failed",
    "Goal refinement failed (%s)": "Goal refinement failed",
    "Graph indexing failed for chunk #%s: %s": "Graph indexing failed",
    "Index configuration failed for document #%s: %s": "Index configuration failed",
    "Model test failed (%s)": "Model test failed",
    "Password reset requested for user %s": "Password reset requested",
    "Post-verification unavailable (%s)": "Post-verification unavailable",
    "Question cache lookup failed (%s)": "Question cache lookup failed",
    "Question refinement failed (%s)": "Question refinement failed",
    "Semantic cache update failed (%s)": "Semantic cache update failed",
    "Stored chat graph unavailable (%s)": "Stored chat graph unavailable",
    "Vector indexing failed for document #%s: %s": "Vector indexing failed",
    "Verification requested for user %s": "Verification requested",
    "Task %(name)s[%(id)s] received": "Task received",
    "Task %(name)s[%(id)s] succeeded in %(runtime)ss: %(return_value)s": "Task succeeded",
    "Task %(name)s[%(id)s] retry: %(exc)s": "Task retry",
    "Task %(name)s[%(id)s] %(description)s: %(exc)s": "Task failed",
}


def _application_message(record: logging.LogRecord) -> str:
    template = record.msg
    if type(template) is str:
        if record.name == "celery.apps.worker" and template == "%s ready.":
            args = record.args
            if type(args) is tuple and len(args) == 1 and type(args[0]) is str:
                hostname = gethostname()
                for role in ("worker-default", "worker-evaluation"):
                    if args[0] == f"{role}@{hostname}":
                        return f"{role}@<local> ready."
            return "Worker ready."
        if (
            record.name == "app.security.login_limits"
            and template == PASSWORD_LOGIN_EVENT
        ):
            args = record.args
            if type(args) is tuple and len(args) == 3:
                status, account, source = args
                if (
                    type(status) is int
                    and 100 <= status <= 599
                    and type(account) is str
                    and _LOGIN_REF.fullmatch(account)
                    and type(source) is str
                    and _LOGIN_REF.fullmatch(source)
                ):
                    return PASSWORD_LOGIN_EVENT % args
        if record.name == "api_server" and template == "Model test failed (%s, %s)":
            args = record.args
            if type(args) is tuple and len(args) == 2:
                stage, error = args
                if type(stage) is str and stage in {"configuration", "llm", "dspy"}:
                    kind = (
                        error
                        if type(error) is str and error in _MODEL_TEST_ERRORS
                        else "OtherError"
                    )
                    return f"Model test failed ({stage}, {kind})"
        if template in _FIXED_EVENTS:
            return template
        if template in _COUNT_EVENTS:
            counts = record.args
            if (
                type(counts) is tuple
                and len(counts) == _COUNT_EVENTS[template]
                and all(type(n) is int and 0 <= n <= 2**31 - 1 for n in counts)
            ):
                return template % counts
        return _EVENT_LABELS.get(template, "Application diagnostic")
    return "Application diagnostic"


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
            message = _application_message(record)

        safe = copy(record)
        safe.msg, safe.args = message, ()
        safe.exc_info = safe.exc_text = safe.stack_info = None
        return super().format(safe)


_FORMAT = "%(asctime)s - %(name)s:%(lineno)d - %(levelname)s - %(message)s"


def protect_log_handlers(logger):
    for handler in logger.handlers:
        if isinstance(handler, logging.StreamHandler):
            handler.setFormatter(RequestDiagnosticFormatter(_FORMAT))


def protect_server_logs():
    # Uvicorn can replace its own handlers after the application was imported.
    for name in ("uvicorn", "uvicorn.access", "uvicorn.error"):
        protect_log_handlers(logging.getLogger(name))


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
