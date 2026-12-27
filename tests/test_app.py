import os, tempfile
tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{tmp}/t.db"
os.environ["UPLOAD_DIR"] = f"{tmp}/up"
from fastapi.testclient import TestClient
from backend import main
from ml.counter import LineCounter

def box(x):
    return [x - 10, 0, x + 10, 20]

def test_counts_once_even_if_it_returns():
    c = LineCounter(100)
    for x in (50, 90, 130, 60, 140):
        c.update(1, box(x), "box")
    assert c.total == 1

def test_jitter_on_line_is_ignored():
    c = LineCounter(100)
    for x in (98, 102, 99, 103):
        c.update(1, box(x), "box")
    assert c.total == 0

def test_upload_and_history(monkeypatch):
    monkeypatch.setattr(main, "run_count", lambda p: {"total": 2, "by_class": {"box": 2}})
    client = TestClient(main.app)
    assert client.post("/api/runs", files={"file": ("a.mp4", b"x")}).status_code == 202
    assert client.get("/api/runs").json()[0]["result"]["total"] == 2

def test_rejects_non_video():
    r = TestClient(main.app).post("/api/runs", files={"file": ("a.txt", b"x")})
    assert r.status_code == 400
