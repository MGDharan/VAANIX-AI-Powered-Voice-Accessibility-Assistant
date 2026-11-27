"""Tests for web_app.py — verifies headless startup without secret keys."""
from __future__ import annotations

import os
from unittest.mock import patch

from fastapi.testclient import TestClient

import web_app


def _make_clean_client(monkeypatch) -> TestClient:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    with patch("web_app.get_gemini_key", return_value=None):
        app = web_app.create_app()
        return TestClient(app)


def test_root_serves_jarvis_hud(monkeypatch):
    client = _make_clean_client(monkeypatch)
    res = client.get("/")
    assert res.status_code == 200
    assert "JARVIS // Command Center" in res.text
    assert "Command &amp; AI Console" in res.text


def test_health_and_status_without_keys(monkeypatch):
    client = _make_clean_client(monkeypatch)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    status = client.get("/api/status")
    assert status.status_code == 200
    body = status.json()
    assert body["keys"]["gemini"]["configured"] is False
    assert body["keys"]["gemini"]["message"] == "Key not set"
    assert body["keys"]["openai"]["configured"] is False


def test_local_commands_work_without_keys(monkeypatch):
    client = _make_clean_client(monkeypatch)

    help_res = client.post("/api/command", json={"command": "help"}).json()
    assert help_res["ok"] is True
    assert help_res["mode"] == "local"
    assert "Available local commands" in help_res["reply"]

    calc_res = client.post("/api/command", json={"command": "calc (10 + 5) * 2"}).json()
    assert calc_res["ok"] is True
    assert calc_res["reply"] == "(10 + 5) * 2 = 30"

    status_res = client.post("/api/command", json={"command": "status"}).json()
    assert status_res["ok"] is True
    assert "CPU:" in status_res["reply"]


def test_ai_prompt_without_key_returns_clear_message(monkeypatch):
    client = _make_clean_client(monkeypatch)
    res = client.post("/api/command", json={"command": "Summarize my day"})
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is False
    assert body["key_missing"] is True
    assert "key not set" in body["reply"].lower()


def test_memory_crud(monkeypatch, tmp_path):
    mem_file = tmp_path / "long_term.json"
    monkeypatch.setattr("memory.memory_manager.MEMORY_PATH", mem_file)
    monkeypatch.setattr("memory.memory_manager._memory_cache", None)

    client = _make_clean_client(monkeypatch)
    up = client.post("/api/memory", json={"category": "notes", "key": "docker", "value": "port 3000"})
    assert up.status_code == 200
    assert up.json()["memory"]["notes"]["docker"]["value"] == "port 3000"

    delete = client.delete("/api/memory/notes/docker")
    assert delete.status_code == 200

