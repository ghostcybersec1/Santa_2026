"""Exercise real HTTP contracts, initialization, inference and integer replay offline."""

import asyncio
import json
from pathlib import Path
import httpx
import pytest
from src.api.main import create_app
from src.solver.native import executables

EXAMPLE = json.loads(Path("examples/puzzle.json").read_text())


@pytest.fixture(scope="module")
def api_request(tmp_path_factory):
    root = tmp_path_factory.mktemp("service")
    app = create_app(root)

    async def call(path, data=None):
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://local"
            ) as client:
                return (
                    await client.get(path) if data is None else await client.post(path, json=data)
                )

    return lambda path, data=None: asyncio.run(call(path, data))


def test_fallback_and_trace(api_request):
    assert api_request("/health").json() == {"status": "ok", "selector": "fixed", "evidence": False}
    assert api_request("/v1/summary").status_code == 503
    r = api_request("/v1/solve", EXAMPLE)
    assert r.is_success
    result = r.json()
    assert result["instructions"] == len(result["trace"]) <= result["baseline"]
    assert {row["result"] for row in result["trace"] if row["hit"]} == set(EXAMPLE["targets"])
    assert api_request("/v1/verify", {**EXAMPLE, "program": result["program"]}).json()["valid"]
    invalid = result["program"] + [["-", 1, 1, 0]]
    assert api_request("/v1/verify", {**EXAMPLE, "program": invalid}).status_code == 422


def test_solver_edges(api_request):
    tiny = {"starting_values": [3], "targets": [1, 2, 5, 8], "value_limit": 9}
    result = api_request("/v1/solve", tiny).json()
    assert result["method"] == "exact" and result["instructions"] == 4
    p = {**EXAMPLE, "targets": [2, 5]}
    assert api_request("/v1/solve", p).json()["program"] == []
    p = {"starting_values": [10**9], "targets": [10**18], "value_limit": 10**18}
    assert api_request("/v1/verify", {**p, "program": [["*", 0, 0, 0]]}).json()["instructions"] == 1


@pytest.mark.parametrize(
    "change",
    [
        {"starting_values": []},
        {"targets": [True]},
        {"value_limit": 0},
        {"targets": [0]},
        {"targets": [3, 3]},
        {"targets": [10**18 + 1]},
        {"targets": [1.5]},
        {"starting_values": [1] * 9},
        {"targets": list(range(1, 34))},
        {"value_limit": 10},
        {"unknown": "field"},
    ],
)
def test_strict_validation(api_request, change):
    assert api_request("/v1/solve", {**EXAMPLE, **change}).status_code == 422


@pytest.mark.skipif(not Path("artifacts/selector.joblib").exists(), reason="requires a local model")
def test_artifact_mismatch(tmp_path):
    from src.inference_pipeline.solve import Calculator
    import os
    from unittest.mock import patch

    folder = tmp_path / "artifacts"
    folder.mkdir()
    (folder / "summary.json").write_text('{"model_sha256":"invalid"}')
    (folder / "selector.joblib").write_bytes(b"not a model")
    with patch.dict(os.environ, {"ELF_BIN": str(executables()[0].parent)}):
        with pytest.raises(RuntimeError, match="checksum"):
            Calculator(tmp_path)
