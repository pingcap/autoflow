import ssl

import pytest
from pymysql import OperationalError
from pymysql.connections import Connection
from pymysql.constants import CLIENT
from sqlalchemy import create_engine

from app.core import db_tls


def test_sync_driver_receives_verifying_context(monkeypatch):
    engine = create_engine("mysql+pymysql://test@localhost/test")
    db_tls.require_sync_tls(engine)
    monkeypatch.setattr(Connection, "connect", lambda self: None)
    args, params = engine.dialect.create_connect_args(engine.url)
    (hook,) = engine.dialect.dispatch.do_connect
    driver = hook(engine.dialect, None, args, params)
    assert driver.ssl
    assert driver.ctx.verify_mode == ssl.CERT_REQUIRED
    assert driver.ctx.check_hostname
    assert driver.ctx.minimum_version >= ssl.TLSVersion.TLSv1_2
    engine.dispose()


@pytest.mark.parametrize("offers_tls", [False, True])
def test_sync_client_requires_tls_before_authentication(monkeypatch, offers_tls):
    connection = db_tls._TLSConnection(defer_connect=True, ssl=db_tls.get_ssl_context())
    connection.server_capabilities = CLIENT.SSL if offers_tls else 0
    called = []
    monkeypatch.setattr(
        Connection, "_request_authentication", lambda self: called.append(self)
    )
    if offers_tls:
        connection._request_authentication()
        assert called == [connection]
    else:
        with pytest.raises(OperationalError, match="required TLS"):
            connection._request_authentication()
        assert called == []
