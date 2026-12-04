import base64
import enum
import json
import warnings
from urllib.parse import quote, urlsplit
from uuid import UUID

from pydantic import (
    AnyUrl,
    Field,
    HttpUrl,
    SecretStr,
    ValidationInfo,
    field_validator,
    computed_field,
    model_validator,
)
from pydantic_core import MultiHostUrl
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing_extensions import Self

from app.security.generation_limits import GenerationLimits
from app.utils.aes import validate_separate_keys


class Environment(str, enum.Enum):
    LOCAL = "local"
    STAGING = "staging"
    PRODUCTION = "production"


class AdminRole(str, enum.Enum):
    USAGE_ANALYST = "usage_analyst"
    KNOWLEDGE_BASE_OPERATOR = "knowledge_base_operator"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore",
        hide_input_in_errors=True,
    )
    API_V1_STR: str = "/api/v1"
    SECRET_KEY: str
    DATA_ENCRYPTION_KEY: SecretStr
    SIDECAR_AUTH_TOKEN: SecretStr | None = None
    LOCAL_MODEL_SERVICE_ORIGIN: str = "http://local-embedding-reranker:5001"
    DOMAIN: str = "localhost"
    ENVIRONMENT: Environment = Environment.PRODUCTION
    ENABLE_API_DOCS: bool = False
    ADMIN_ROLE_GRANTS: dict[UUID, frozenset[AdminRole]] = Field(default_factory=dict)
    UPLOAD_MAX_REQUEST_BYTES: int = Field(default=50 * 1024 * 1024, gt=0)
    UPLOAD_MAX_FILES: int = Field(default=16, gt=0)
    LOG_LEVEL: str = "INFO"
    SQLALCHEMY_LOG_LEVEL: str = "WARNING"

    SESSION_COOKIE_NAME: str = "session"
    SESSION_COOKIE_MAX_AGE: int = Field(default=3600 * 24, ge=60, le=3600 * 24 * 90)
    SESSION_COOKIE_SECURE: bool = True

    @field_validator("SESSION_COOKIE_SECURE")
    @classmethod
    def _validate_session_cookie_secure(
        cls, secure: bool, info: ValidationInfo
    ) -> bool:
        if not secure and info.data.get("ENVIRONMENT") != Environment.LOCAL:
            raise ValueError("Secure cookies are required outside local development.")
        return secure

    CRAWLER_ALLOWED_PRIVATE_ORIGINS: list[str] = Field(
        default_factory=list, max_length=100
    )

    LANGFUSE_ALLOWED_ORIGINS: list[str] = Field(default_factory=list, max_length=100)

    VERIFICATION_ALLOWED_ORIGINS: list[str] = Field(
        default_factory=list, max_length=100
    )
    RERANKER_ALLOWED_ORIGINS: list[str] = Field(default_factory=list, max_length=100)

    @field_validator(
        "CRAWLER_ALLOWED_PRIVATE_ORIGINS",
        "LANGFUSE_ALLOWED_ORIGINS",
        "VERIFICATION_ALLOWED_ORIGINS",
        "RERANKER_ALLOWED_ORIGINS",
    )
    @classmethod
    def validate_exact_origins(cls, values):
        for value in values:
            parsed = urlsplit(value)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
                or parsed.path not in {"", "/"}
                or parsed.query
                or parsed.fragment
                or "*" in value
                or "\\" in value
                or any(ord(c) < 33 for c in value)
            ):
                raise ValueError("Expected an exact HTTP(S) origin")
            # Parsing the port also rejects malformed or out-of-range values.
            _ = parsed.port
        return values

    BROWSER_ID_COOKIE_NAME: str = "bid"
    BROWSER_ID_COOKIE_MAX_AGE: int = 3600 * 24 * 365 * 2

    @property
    def openapi_url(self) -> str | None:
        return f"{self.API_V1_STR}/openapi.json" if self.ENABLE_API_DOCS else None

    @computed_field  # type: ignore[misc]
    @property
    def server_host(self) -> str:
        # Use HTTPS for anything other than local development
        if self.ENVIRONMENT == Environment.LOCAL:
            return f"http://{self.DOMAIN}"
        return f"https://{self.DOMAIN}"

    BACKEND_CORS_ORIGINS: list[AnyUrl] | str = []
    BACKEND_CORS_ORIGIN_REGEXP: str | None = None

    @field_validator("BACKEND_CORS_ORIGINS", mode="before")
    @classmethod
    def _validate_cors_origins(cls, value):
        if isinstance(value, str):
            if value.lstrip().startswith("["):
                value = json.loads(value)
            else:
                value = [origin.strip() for origin in value.split(",")]
        if not isinstance(value, list):
            raise ValueError("Expected a list of HTTP(S) origins")
        return cls.validate_exact_origins([str(origin) for origin in value])

    @field_validator("BACKEND_CORS_ORIGIN_REGEXP")
    @classmethod
    def _ignore_cors_regex(cls, value: str | None) -> None:
        if value:
            warnings.warn(
                "BACKEND_CORS_ORIGIN_REGEXP is ignored. Register exact browser "
                "origins in BACKEND_CORS_ORIGINS.",
                UserWarning,
                stacklevel=2,
            )
        return None

    PROJECT_NAME: str = "TiDB.AI"
    SENTRY_DSN: HttpUrl | None = None
    SENTRY_TRACES_SAMPLE_RATE: float = 1.0
    # Retained for configuration compatibility. Profiles use a separate envelope.
    SENTRY_PROFILES_SAMPLE_RATE: float = 0.0

    @model_validator(mode="after")
    def _validate_sentry_sample_rate(self) -> Self:
        if not self.SENTRY_DSN:
            return self
        if self.SENTRY_TRACES_SAMPLE_RATE < 0 or self.SENTRY_TRACES_SAMPLE_RATE > 1:
            raise ValueError("SENTRY_TRACES_SAMPLE_RATE must be between 0 and 1")
        if self.SENTRY_PROFILES_SAMPLE_RATE < 0 or self.SENTRY_PROFILES_SAMPLE_RATE > 1:
            raise ValueError("SENTRY_PROFILES_SAMPLE_RATE must be between 0 and 1")
        return self

    LOCAL_FILE_STORAGE_PATH: str = "/shared/data"

    TIDB_HOST: str = "127.0.0.1"
    TIDB_PORT: int = 4000
    TIDB_USER: str = "root"
    TIDB_PASSWORD: SecretStr = SecretStr("")
    TIDB_DATABASE: str
    TIDB_SSL: bool = True

    ENABLE_QUESTION_CACHE: bool = False

    LOGIN_REDIS_URL: SecretStr | None = None
    GENERATION_REDIS_URL: SecretStr | None = None
    GENERATION_LIMITS: GenerationLimits = Field(default_factory=GenerationLimits)
    GENERATION_QUOTA_NAMESPACE: str = Field(
        default="autoflow", pattern=r"^[a-zA-Z0-9_-]{1,32}$"
    )
    CELERY_BROKER_URL: str = "redis://redis:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://redis:6379/0"

    TIDB_AI_CHAT_ENDPOINT: str | None = None
    TIDB_AI_API_KEY: SecretStr | None = None

    COMPLIED_INTENT_ANALYSIS_PROGRAM_PATH: str | None = None
    COMPLIED_PREREQUISITE_ANALYSIS_PROGRAM_PATH: str | None = None

    # NOTICE: EMBEDDING_DIMS and EMBEDDING_MAX_TOKENS is deprecated and
    # will be removed in the future.
    EMBEDDING_DIMS: int = 1536
    EMBEDDING_MAX_TOKENS: int = 2048

    EVALUATION_OPENAI_API_KEY: str | None = None

    @model_validator(mode="after")
    def _require_deployment_database_credentials(self) -> Self:
        if self.ENVIRONMENT == Environment.LOCAL:
            return self
        # TiDB Cloud prefixes usernames with the cluster identifier.
        username = self.TIDB_USER.strip()
        if not username or username.rsplit(".", 1)[-1].lower() == "root":
            raise ValueError(
                "Set TIDB_USER to a dedicated application database account"
            )
        if not self.TIDB_PASSWORD.get_secret_value().strip():
            raise ValueError("Set TIDB_PASSWORD for the application database account")
        return self

    def _database_uri(self, scheme: str) -> MultiHostUrl:
        return MultiHostUrl.build(
            scheme=scheme,
            username=quote(self.TIDB_USER, safe=""),
            password=quote(self.TIDB_PASSWORD.get_secret_value(), safe=""),
            host=self.TIDB_HOST,
            port=self.TIDB_PORT,
            path=self.TIDB_DATABASE,
        )

    # Connection URIs carry the usable password. Keep them out of settings dumps.
    @property
    def SQLALCHEMY_DATABASE_URI(self) -> MultiHostUrl:
        return self._database_uri("mysql+pymysql")

    @property
    def SQLALCHEMY_ASYNC_DATABASE_URI(self) -> MultiHostUrl:
        return self._database_uri("mysql+asyncmy")

    @model_validator(mode="after")
    def _validate_secrets(self) -> Self:
        secret = self.SECRET_KEY
        if not secret:
            raise ValueError(
                "Please set a secret key using the SECRET_KEY environment variable."
            )

        min_length = 32
        if len(secret.encode()) < min_length:
            message = (
                "The SECRET_KEY is too short, "
                f"please use a longer secret, at least {min_length} characters."
            )
            raise ValueError(message)
        try:
            encryption_key = base64.b64decode(
                self.DATA_ENCRYPTION_KEY.get_secret_value(), validate=True
            )
        except (ValueError, TypeError):
            raise ValueError(
                "DATA_ENCRYPTION_KEY must be a base64-encoded 32-byte key"
            ) from None
        if len(encryption_key) != 32:
            raise ValueError(
                "DATA_ENCRYPTION_KEY must contain 32 securely generated bytes"
            )
        validate_separate_keys(encryption_key, secret.encode())
        return self


settings = Settings()  # type: ignore
