"""Exercise the running API and Streamlit service with a synthetic puzzle."""

import json
import os
from pathlib import Path
from urllib.request import Request, urlopen


def main():
    api = "http://127.0.0.1:" + os.getenv("API_PORT", "8000")
    ui = "http://127.0.0.1:" + os.getenv("DASHBOARD_PORT", "8501")

    def send(path, body=None):
        req = Request(
            api + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=15) as response:
            return json.load(response)

    health = send("/health")
    assert health["status"] == "ok"
    if health["evidence"]:
        report = send("/v1/summary")
        assert report["verified_rows"] == 1000
    puzzle = json.loads(Path("examples/puzzle.json").read_text())
    result = send("/v1/solve", puzzle)
    checked = send("/v1/verify", dict(**puzzle, program=result["program"]))
    assert checked["valid"] and checked["instructions"] == result["instructions"]
    with urlopen(ui + "/_stcore/health", timeout=10) as response:
        assert response.status == 200
    print("FastAPI and Streamlit passed", health, checked)


if __name__ == "__main__":
    main()
