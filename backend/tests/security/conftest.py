"""Isolated security tests must never use deployment credentials or services."""

import os
import pytest
import base64
import secrets

os.environ.update(
    SECRET_KEY=secrets.token_urlsafe(48),
    DATA_ENCRYPTION_KEY=base64.b64encode(secrets.token_bytes(32)).decode(),
    ENVIRONMENT="local",
    TIDB_HOST="127.0.0.1",
    TIDB_DATABASE="autoflow_security_test",
    TIDB_USER="security_test",
    TIDB_PASSWORD="unused-test-password",
    TIDB_SSL="false",
    SENTRY_DSN="",
    DEEPEVAL_TELEMETRY_OPT_OUT="YES",
    OTEL_SDK_DISABLED="true",
    LITELLM_LOCAL_MODEL_COST_MAP="True",
)


@pytest.fixture
def localhost_certificate(tmp_path):
    from datetime import datetime, timedelta, timezone
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.now(timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(hours=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName("localhost")]), critical=False
        )
        .sign(key, hashes.SHA256())
    )
    certfile, keyfile = tmp_path / "certificate.pem", tmp_path / "key.pem"
    certfile.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    keyfile.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )

    return certfile, keyfile
