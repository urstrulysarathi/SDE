
import unittest
import threading

from http.server import (
    BaseHTTPRequestHandler,
    ThreadingHTTPServer
)

from sde.transport_security import (
    validate_endpoint,
    validate_action,
    request_json,
    strict_json_loads,
    MAX_RESPONSE_BYTES,
    MAX_ACTION_LENGTH
)


class SecurityTestHandler(BaseHTTPRequestHandler):

    redirected_requests = 0

    def log_message(self, *args):
        pass

    def do_POST(self):

        length = int(
            self.headers.get("Content-Length", 0)
        )

        self.rfile.read(length)

        if self.path == "/redirect":

            self.send_response(302)
            self.send_header(
                "Location", "/destination"
            )
            self.end_headers()
            return

        if self.path == "/destination":

            type(self).redirected_requests += 1

        if self.path == "/oversized":

            body = b"x" * (
                MAX_RESPONSE_BYTES + 1
            )

        elif self.path == "/duplicate":

            body = b'{"value":1,"value":2}'

        elif self.path == "/nonfinite":

            body = b'{"value":NaN}'

        elif self.path == "/invalid":

            body = b"invalid JSON"

        else:

            body = b'{"status":"ok"}'

        self.send_response(200)

        self.send_header(
            "Content-Type",
            "application/json"
        )

        self.send_header(
            "Content-Length",
            str(len(body))
        )

        self.end_headers()

        try:
            self.wfile.write(body)
        except (
            BrokenPipeError,
            ConnectionResetError
        ):
            pass

    def do_GET(self):

        if self.path == "/destination":

            type(self).redirected_requests += 1

        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')


class TransportSecurityTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            SecurityTestHandler
        )

        cls.thread = threading.Thread(
            target=cls.server.serve_forever,
            daemon=True
        )

        cls.thread.start()

        cls.base_url = (
            "http://127.0.0.1:"
            + str(cls.server.server_port)
        )

    @classmethod
    def tearDownClass(cls):

        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def test_valid_json(self):

        self.assertEqual(
            validate_action('{"experiment":1}'),
            {"experiment": 1}
        )

    def test_duplicate_keys(self):

        with self.assertRaises(ValueError):
            validate_action('{"x":1,"x":2}')

    def test_nested_duplicate_keys(self):

        with self.assertRaises(ValueError):
            validate_action(
                '{"x":{"a":1,"a":2}}'
            )

    def test_nan(self):

        with self.assertRaises(ValueError):
            validate_action('{"x":NaN}')

    def test_infinity(self):

        with self.assertRaises(ValueError):
            validate_action('{"x":Infinity}')

    def test_negative_infinity(self):

        with self.assertRaises(ValueError):
            validate_action('{"x":-Infinity}')

    def test_float_overflow(self):

        with self.assertRaises(ValueError):
            validate_action('{"x":1e999}')

    def test_oversized_action(self):

        with self.assertRaises(ValueError):
            validate_action(
                "x" * (MAX_ACTION_LENGTH + 1)
            )

    def test_non_string_action(self):

        with self.assertRaises(ValueError):
            validate_action({"experiment": 1})

    def test_https_endpoint(self):

        self.assertEqual(
            validate_endpoint(
                "https://example.com/api"
            ),
            "https://example.com/api"
        )

    def test_loopback_endpoint(self):

        self.assertEqual(
            validate_endpoint(self.base_url),
            self.base_url
        )

    def test_remote_http(self):

        with self.assertRaises(ValueError):
            validate_endpoint(
                "http://example.com"
            )

    def test_file_protocol(self):

        with self.assertRaises(ValueError):
            validate_endpoint(
                "file:///etc/passwd"
            )

    def test_ftp_protocol(self):

        with self.assertRaises(ValueError):
            validate_endpoint(
                "ftp://example.com"
            )

    def test_embedded_credentials(self):

        with self.assertRaises(ValueError):
            validate_endpoint(
                "https://user:password@example.com"
            )

    def test_invalid_port(self):

        with self.assertRaises(ValueError):
            validate_endpoint(
                "https://example.com:99999"
            )

    def test_url_fragment(self):

        with self.assertRaises(ValueError):
            validate_endpoint(
                "https://example.com/#fragment"
            )

    def test_url_control_character(self):

        with self.assertRaises(ValueError):
            validate_endpoint(
                "https://example.com/\n"
            )

    def test_invalid_timeout(self):

        with self.assertRaises(ValueError):
            request_json(
                self.base_url,
                {},
                timeout=0
            )

    def test_valid_http_response(self):

        result = request_json(
            self.base_url + "/valid",
            {"test": True},
            timeout=5
        )

        self.assertEqual(
            result,
            {"status": "ok"}
        )

    def test_redirect_blocked(self):

        SecurityTestHandler.redirected_requests = 0

        with self.assertRaises(ValueError):
            request_json(
                self.base_url + "/redirect",
                {},
                timeout=5
            )

        self.assertEqual(
            SecurityTestHandler.redirected_requests,
            0
        )

    def test_oversized_http_response(self):

        with self.assertRaises(ValueError):
            request_json(
                self.base_url + "/oversized",
                {},
                timeout=5
            )

    def test_duplicate_http_response(self):

        with self.assertRaises(ValueError):
            request_json(
                self.base_url + "/duplicate",
                {},
                timeout=5
            )

    def test_nonfinite_http_response(self):

        with self.assertRaises(ValueError):
            request_json(
                self.base_url + "/nonfinite",
                {},
                timeout=5
            )

    def test_invalid_http_response(self):

        with self.assertRaises(ValueError):
            request_json(
                self.base_url + "/invalid",
                {},
                timeout=5
            )


if __name__ == "__main__":
    unittest.main()
