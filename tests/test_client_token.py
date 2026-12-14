"""Client bearer tokens: the direct server check, the client header and the CLI option."""

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request
from support.runtime import fake_runtime_factory

from kcoral import Client, Program
from kcoral.config import ServerConfig
from kcoral.server import app as app_module
from kcoral.server.app import create_app
from kcoral.server.cli import _python_arguments, build_parser, config_from_args


def seven():
    program = Program()
    module = program.upload(id="m", kind="module", source="def seven():\n    return 7\n")
    function = program.get_function(id="seven", module=module, name="seven")
    program.return_(key="value", value=program.run(id="value", fn=function))
    return program


def test_direct_execute_needs_the_token_and_health_does_not(tmp_path):
    config = ServerConfig(
        device="cpu",
        sandbox="none",
        max_requests_per_worker=0,
        log_console=False,
        disk_cache_dir=tmp_path / "cache",
        client_token="secret",
    )
    with TestClient(create_app(config, runtime_factory=fake_runtime_factory)) as server:
        assert server.get("/health").status_code == 200
        refused = server.post("/execute", content=b"{}")
        assert refused.status_code == 401
        assert refused.headers["www-authenticate"] == "Bearer"
        assert refused.json()["error"]["kind"] == "unauthorized"
        wrong = server.post("/execute", content=b"{}", headers={"Authorization": "Bearer secrets"})
        assert wrong.status_code == 401
        server.headers["Authorization"] = "Bearer secret"
        client = Client("http://testserver")
        client.close()
        client._http = server
        assert client.execute(seven()).results["value"] == 7


def test_router_slots_skip_the_direct_check():
    def request(authorization=None, tunnel=False):
        headers = [] if authorization is None else [(b"authorization", authorization.encode())]
        state = {"kcoral_tunnel": True} if tunnel else {}
        return Request({"type": "http", "headers": headers, "state": state})

    authorized = app_module._client_authorized
    assert authorized(request(), None)
    assert not authorized(request(), "secret")
    assert authorized(request("Bearer secret"), "secret")
    assert not authorized(request("Bearer secrets"), "secret")
    assert not authorized(request("secret"), "secret")
    assert authorized(request(tunnel=True), "secret")


def test_client_sends_the_token_as_a_bearer_header():
    with Client("http://unused", client="agent", token="secret") as client:
        assert client._http.headers["authorization"] == "Bearer secret"
        assert client._http.headers["x-kcoral-client"] == "agent"
    with Client("http://unused") as client:
        assert "authorization" not in client._http.headers


def test_tokens_stay_out_of_logs_and_child_arguments(monkeypatch):
    described = app_module._describe(ServerConfig(client_token="secret", node_token="node"))
    assert described["client_token"] == described["node_token"] == "<redacted>"
    monkeypatch.setenv("KCORAL_CLIENT_TOKEN", "from-env")
    assert config_from_args(build_parser().parse_args([])).client_token == "from-env"
    flagged = build_parser().parse_args(["--client-token", "flag"])
    assert config_from_args(flagged).client_token == "flag"
    with pytest.raises(SystemExit):
        config_from_args(build_parser().parse_args(["--client-token", ""]))
    assert _python_arguments(["--client-token", "flag", "--port", "9"]) == ["--port", "9"]
