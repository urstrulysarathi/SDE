
"""Restricted HTTP transport and strict JSON decoding."""

import json
import math
import urllib.request
import urllib.parse


MAX_RESPONSE_BYTES = 2_000_000
MAX_ACTION_LENGTH = 16_000


class NoRedirectHandler(
    urllib.request.HTTPRedirectHandler
):
    def redirect_request(
        self, req, fp, code, msg, headers, newurl
    ):
        raise ValueError("HTTP redirects are prohibited")


def reject_duplicates(pairs):
    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")

        result[key] = value

    return result


def reject_constant(value):
    raise ValueError("Nonfinite JSON constant")


def finite_float(value):
    number = float(value)

    if not math.isfinite(number):
        raise ValueError("Nonfinite JSON number")

    return number


def strict_json_loads(raw):
    return json.loads(
        raw,
        object_pairs_hook=reject_duplicates,
        parse_constant=reject_constant,
        parse_float=finite_float
    )


def validate_endpoint(url):
    if not isinstance(url, str):
        raise ValueError("Invalid endpoint")

    if any(ord(char) < 33 or ord(char) == 127
           for char in url):
        raise ValueError("Invalid URL characters")

    parsed = urllib.parse.urlsplit(url)

    if not parsed.hostname:
        raise ValueError("Missing endpoint hostname")

    if (
        parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
    ):
        raise ValueError("Unsupported URL component")

    if parsed.port is not None:
        if not 1 <= parsed.port <= 65535:
            raise ValueError("Invalid port")

    if parsed.scheme == "https":
        return url

    if (
        parsed.scheme == "http"
        and parsed.hostname in (
            "localhost",
            "127.0.0.1",
            "::1"
        )
    ):
        return url

    raise ValueError(
        "Use HTTPS or a loopback HTTP endpoint"
    )


def request_json(
    url,
    payload,
    headers=None,
    timeout=60
):
    validate_endpoint(url)

    if (
        type(timeout) not in (int, float)
        or not math.isfinite(timeout)
        or not 0 < timeout <= 300
    ):
        raise ValueError("Invalid timeout")

    request_headers = {
        "Content-Type": "application/json"
    }

    if headers:
        request_headers.update(headers)

    request = urllib.request.Request(
        url,
        data=json.dumps(
            payload,
            allow_nan=False
        ).encode("utf-8"),
        headers=request_headers,
        method="POST"
    )

    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        NoRedirectHandler()
    )

    with opener.open(
        request,
        timeout=timeout
    ) as response:

        raw = response.read(
            MAX_RESPONSE_BYTES + 1
        )

        if len(raw) > MAX_RESPONSE_BYTES:
            raise ValueError("Response too large")

    return strict_json_loads(
        raw.decode("utf-8")
    )


def validate_action(raw):
    if (
        not isinstance(raw, str)
        or len(raw) > MAX_ACTION_LENGTH
    ):
        raise ValueError("Invalid action size")

    return strict_json_loads(raw)
