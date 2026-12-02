"""Unit tests for the FastAPI mobile PWA backend (`mobile_app/main.py`)."""

import io
import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

import mobile_app.main as mobile_main


client = TestClient(mobile_main.app)


def test_health_endpoint():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["max_upload_mb"] == 50


def test_reject_unsupported_extension():
    resp = client.post(
        "/api/measure-box",
        files={"video": ("malicious.exe", b"MZ\x90\x00", "application/octet-stream")},
    )
    assert resp.status_code == 400
    assert "Unsupported file type" in resp.json()["detail"]


def test_reject_empty_upload():
    resp = client.post(
        "/api/measure-box",
        files={"video": ("empty.mp4", b"", "video/mp4")},
    )
    assert resp.status_code == 400
    assert "Empty upload" in resp.json()["detail"]


def test_reject_oversized_upload(monkeypatch):
    monkeypatch.setattr(mobile_main, "MAX_UPLOAD_BYTES", 100)
    resp = client.post(
        "/api/measure-box",
        files={"video": ("big.mp4", b"x" * 250, "video/mp4")},
    )
    assert resp.status_code == 413


def test_api_key_enforcement(monkeypatch):
    monkeypatch.setattr(mobile_main, "API_KEY", "secret-token")
    resp_unauth = client.post(
        "/api/measure-box",
        files={"video": ("clip.mp4", b"abc", "video/mp4")},
    )
    assert resp_unauth.status_code == 401
