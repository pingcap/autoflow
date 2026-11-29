import ipaddress
import re
from urllib.parse import urlsplit


_HOST_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")


def chat_origin(value: str | None) -> str:
    """Keep an HTTP origin for statistics, including referrers from older clients."""
    if (
        not value
        or len(value) > 8192
        or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in value)
    ):
        return "unknown"
    try:
        url = urlsplit(value)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
        ):
            return "unknown"
        host = url.hostname
        if ":" in host:
            if "%" in host:
                return "unknown"
            host = f"[{ipaddress.IPv6Address(host).compressed}]"
        else:
            host = host.rstrip(".").encode("idna").decode("ascii").lower()
            if len(host) > 253 or not all(
                _HOST_LABEL.fullmatch(label) for label in host.split(".")
            ):
                return "unknown"
        port = url.port
        if port == 0:
            return "unknown"
    except (ValueError, UnicodeError):
        return "unknown"
    default_port = 443 if url.scheme == "https" else 80
    authority = f"{host}:{port}" if port is not None and port != default_port else host
    origin = f"{url.scheme}://{authority}"
    return origin if len(origin) <= 256 else "unknown"
