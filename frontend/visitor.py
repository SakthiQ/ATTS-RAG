"""The network address of the person using the console, passed on to the API.

The API counts failed log-ins, sign-ups and requests per network. The console calls it from its own address, so
without this every visitor looks like one network: a stranger's five wrong passwords would lock an account for its
owner too. The API accepts the forwarded address only from callers it trusts (uvicorn --forwarded-allow-ips, by
default this machine).

ATTS_BEHIND_PROXY=1 says that a proxy which sets X-Forwarded-For (Caddy, Tailscale Funnel) stands in front of the
console. Leave it unset when browsers connect to the console directly: they could then invent the address."""
import ipaddress
import os
from typing import Dict, Iterable


def forwarded_for(header_values: Iterable[str]) -> Dict[str, str]:
    """The header to send to the API, or {} when there is no usable address. Proxies append the address they saw,
    so only the last one was written by our own proxy; anything before it can come from the visitor."""
    if os.getenv("ATTS_BEHIND_PROXY", "").strip().lower() not in ("1", "true", "yes", "on"):
        return {}
    last = ",".join(header_values).rsplit(",", 1)[-1].strip()
    try:
        return {"X-Forwarded-For": str(ipaddress.ip_address(last))}
    except ValueError:
        return {}
