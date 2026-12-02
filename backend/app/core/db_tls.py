import ssl

from pymysql import OperationalError
from pymysql.connections import Connection
from pymysql.constants import CLIENT
from sqlalchemy import event
from sqlalchemy.engine import Engine


def get_ssl_context() -> ssl.SSLContext:
    context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    return context


class _TLSConnection(Connection):
    def _request_authentication(self):
        # PyMySQL otherwise proceeds to authentication on a plaintext connection.
        if not self.server_capabilities & CLIENT.SSL:
            raise OperationalError(2026, "TiDB server does not offer the required TLS")
        return super()._request_authentication()


def require_sync_tls(engine: Engine) -> None:
    context = get_ssl_context()

    @event.listens_for(engine, "do_connect")
    def connect(dialect, connection_record, args, params):
        return _TLSConnection(*args, **params, ssl=context)
