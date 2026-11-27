"""
web_app.py — JARVIS Web Command Center & Headless API Server.

Designed to run both inside Docker (port 3000) and locally without any
required secret keys or .env file. Cloud AI features gracefully report
"key not set" when unconfigured, while local system telemetry, plugin
management, memory management, file vault, and built-in commands work
out of the box.
"""
from __future__ import annotations

import ast
import asyncio
import json
import operator
import os
import platform
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import psutil
import requests
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
import uvicorn

from core.plugin_loader import PluginRegistry, discover_plugins
from memory.config_manager import (
    get_assistant_name,
    get_gemini_key,
    get_plugin_enabled,
    get_user_name,
    save_plugin_enabled,
)
from memory.memory_manager import load_memory, save_memory, update_memory

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "dashboard" / "static"
UPLOADS_DIR = BASE_DIR / "uploads"
ROUTINES_PATH = BASE_DIR / "config" / "routines.json"
START_TIME = time.time()

_PLACEHOLDER_PREFIXES = ("your_", "YOUR_", "sk-placeholder", "changeme", "none", "null")

# Safe AST operators for the built-in `calc` command
_SAFE_OPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _is_real_key(val: Optional[str]) -> bool:
    """Return True only if val looks like a real, non-placeholder API key."""
    if not val:
        return False
    cleaned = val.strip()
    if len(cleaned) < 12:
        return False
    return not any(cleaned.startswith(p) for p in _PLACEHOLDER_PREFIXES)


def _safe_eval_math(expr: str) -> float:
    """Evaluate a basic arithmetic expression safely using Python's AST."""
    tree = ast.parse(expr.strip(), mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent too large")
            return _SAFE_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_eval(node.operand))
        raise ValueError("Unsupported expression")

    return _eval(tree)


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(name).name)
    return cleaned or f"upload_{int(time.time())}.bin"


class CommandRequest(BaseModel):
    command: str = Field(..., min_length=1, max_length=4000)
    provider: Optional[str] = None


class MemoryUpsertRequest(BaseModel):
    category: str = Field(default="notes", min_length=1, max_length=40)
    key: str = Field(..., min_length=1, max_length=80)
    value: str = Field(..., min_length=1, max_length=380)


class SettingsUpdateRequest(BaseModel):
    llm_provider: Optional[str] = None
    gemini_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    ollama_url: Optional[str] = None
    ollama_model: Optional[str] = None


class JarvisWebState:
    """Holds runtime state, plugin registry, and configuration for the web app."""

    def __init__(self) -> None:
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        self.logs: list[str] = []
        self.command_history: list[dict[str, Any]] = []
        self.runtime_keys: dict[str, str] = {}
        self.llm_provider: str = os.getenv("LLM_PROVIDER", "gemini").strip().lower() or "gemini"
        self.ollama_url: str = os.getenv("OLLAMA_URL", "http://host.docker.internal:11434").rstrip("/")
        self.ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2")
        self.openai_base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.registry: PluginRegistry = discover_plugins(
            plugins_dir=BASE_DIR / "plugins",
            core_tool_names=set(),
            logger=self._log,
        )
        self._ws_clients: set[WebSocket] = set()

    def _log(self, msg: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        entry = f"[{ts}] {msg}"
        self.logs.append(entry)
        if len(self.logs) > 200:
            self.logs = self.logs[-200:]

    def get_gemini_api_key(self) -> Optional[str]:
        env_key = os.getenv("GEMINI_API_KEY", "").strip()
        if _is_real_key(env_key):
            return env_key
        rt_key = self.runtime_keys.get("gemini", "")
        if _is_real_key(rt_key):
            return rt_key
        cfg_key = get_gemini_key()
        if _is_real_key(cfg_key):
            return cfg_key
        return None

    def get_openai_api_key(self) -> Optional[str]:
        env_key = os.getenv("OPENAI_API_KEY", "").strip()
        if _is_real_key(env_key):
            return env_key
        rt_key = self.runtime_keys.get("openai", "")
        if _is_real_key(rt_key):
            return rt_key
        return None

    def get_telemetry(self) -> dict[str, Any]:
        cpu_pct = psutil.cpu_percent(interval=None)
        vm = psutil.virtual_memory()
        disk = psutil.disk_usage(str(BASE_DIR))
        net = psutil.net_io_counters()
        return {
            "cpu_percent": round(cpu_pct, 1),
            "cpu_count": psutil.cpu_count(logical=True) or 1,
            "ram_percent": round(vm.percent, 1),
            "ram_used_gb": round(vm.used / (1024**3), 2),
            "ram_total_gb": round(vm.total / (1024**3), 2),
            "disk_percent": round(disk.percent, 1),
            "disk_used_gb": round(disk.used / (1024**3), 1),
            "disk_total_gb": round(disk.total / (1024**3), 1),
            "net_sent_mb": round(net.bytes_sent / (1024**2), 2),
            "net_recv_mb": round(net.bytes_recv / (1024**2), 2),
            "uptime_seconds": int(time.time() - START_TIME),
            "process_count": len(psutil.pids()),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def get_status_payload(self) -> dict[str, Any]:
        gemini_ok = self.get_gemini_api_key() is not None
        openai_ok = self.get_openai_api_key() is not None
        assistant = os.getenv("ASSISTANT_NAME", "").strip() or get_assistant_name()
        user = os.getenv("USER_NAME", "").strip() or get_user_name() or "Commander"
        return {
            "status": "online",
            "assistant_name": assistant,
            "user_name": user,
            "llm_provider": self.llm_provider,
            "ollama_url": self.ollama_url,
            "ollama_model": self.ollama_model,
            "drone_mode": os.getenv("DRONE_MODE", "SIMULATED"),
            "platform": f"{platform.system()} {platform.release()}",
            "python_version": platform.python_version(),
            "uptime_seconds": int(time.time() - START_TIME),
            "keys": {
                "gemini": {
                    "configured": gemini_ok,
                    "message": "Key configured" if gemini_ok else "Key not set",
                },
                "openai": {
                    "configured": openai_ok,
                    "message": "Key configured" if openai_ok else "Key not set",
                },
            },
        }

    def _call_gemini(self, prompt: str, key: str) -> str:
        from google import genai  # type: ignore

        client = genai.Client(api_key=key)
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return (resp.text or "").strip() or "No response generated."

    def _call_openai(self, prompt: str, key: str) -> str:
        resp = requests.post(
            f"{self.openai_base_url}/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={
                "model": self.openai_model,
                "messages": [
                    {"role": "system", "content": "You are JARVIS, a concise and helpful AI assistant."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.4,
            },
            timeout=25,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()

    def _call_ollama(self, prompt: str) -> str:
        resp = requests.post(
            f"{self.ollama_url}/api/chat",
            json={
                "model": self.ollama_model,
                "messages": [
                    {"role": "system", "content": "You are JARVIS, a concise and helpful AI assistant."},
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
            },
            timeout=25,
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("message", {}).get("content", "").strip() or "No response from Ollama."

    def execute_command(self, raw_cmd: str, provider_override: Optional[str] = None) -> dict[str, Any]:
        cmd = raw_cmd.strip()
        lower = cmd.lower()

        if lower in ("help", "?"):
            reply = (
                "Available local commands (work without any API keys):\n"
                "• status / telemetry — Live CPU, RAM, Disk, Network & Uptime\n"
                "• plugins — List discovered JARVIS plugins & status\n"
                "• memory — Show stored long-term memory entries\n"
                "• remember <key>: <value> — Save a note to persistent memory\n"
                "• routines — Inspect configured scheduled routines\n"
                "• calc <expression> — Safe math evaluator (e.g. calc (42 * 8) / 2)\n"
                "• time — Current UTC & server timestamp\n"
                "• <any natural language> — Routes to configured AI provider (Gemini / OpenAI / Ollama)"
            )
            return {"ok": True, "mode": "local", "key_missing": False, "reply": reply}

        if lower in ("status", "sys", "telemetry"):
            t = self.get_telemetry()
            reply = (
                f"System Telemetry — CPU: {t['cpu_percent']}% ({t['cpu_count']} cores) | "
                f"RAM: {t['ram_percent']}% ({t['ram_used_gb']}/{t['ram_total_gb']} GB) | "
                f"Disk: {t['disk_percent']}% ({t['disk_used_gb']}/{t['disk_total_gb']} GB) | "
                f"Uptime: {t['uptime_seconds']}s"
            )
            return {"ok": True, "mode": "local", "key_missing": False, "reply": reply, "telemetry": t}

        if lower == "plugins":
            items = self.registry.list_for_ui()
            if not items:
                return {"ok": True, "mode": "local", "key_missing": False, "reply": "No plugins discovered."}
            lines = [
                f"• {p['name']} — {'ENABLED' if p['enabled'] else 'DISABLED'} ({'valid' if p['valid'] else p['error']})"
                for p in items
            ]
            return {"ok": True, "mode": "local", "key_missing": False, "reply": "\n".join(lines)}

        if lower == "memory":
            mem = load_memory()
            entries = []
            for cat, bucket in mem.items():
                if isinstance(bucket, dict):
                    for k, v in bucket.items():
                        val = v.get("value", "") if isinstance(v, dict) else str(v)
                        entries.append(f"[{cat}] {k}: {val}")
            reply = "\n".join(entries) if entries else "Long-term memory is currently empty."
            return {"ok": True, "mode": "local", "key_missing": False, "reply": reply}

        if lower.startswith("remember "):
            rest = cmd[9:].strip()
            if ":" in rest:
                k, v = rest.split(":", 1)
            elif "=" in rest:
                k, v = rest.split("=", 1)
            else:
                return {
                    "ok": False,
                    "mode": "local",
                    "key_missing": False,
                    "reply": "Format: remember <key>: <value>",
                }
            update_memory({"notes": {k.strip(): v.strip()}})
            return {
                "ok": True,
                "mode": "local",
                "key_missing": False,
                "reply": f"Saved to memory [notes]: {k.strip()} = {v.strip()}",
            }

        if lower == "routines":
            if not ROUTINES_PATH.exists():
                return {"ok": True, "mode": "local", "key_missing": False, "reply": "No routines.json configured."}
            try:
                data = json.loads(ROUTINES_PATH.read_text(encoding="utf-8"))
                return {
                    "ok": True,
                    "mode": "local",
                    "key_missing": False,
                    "reply": json.dumps(data, indent=2),
                }
            except Exception as exc:
                return {"ok": False, "mode": "local", "key_missing": False, "reply": f"Error reading routines: {exc}"}

        if lower == "time":
            now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            return {"ok": True, "mode": "local", "key_missing": False, "reply": f"Server time: {now}"}

        if lower.startswith("calc "):
            expr = cmd[5:].strip()
            try:
                val = _safe_eval_math(expr)
                display = int(val) if val.is_integer() else round(val, 6)
                return {"ok": True, "mode": "local", "key_missing": False, "reply": f"{expr} = {display}"}
            except Exception as exc:
                return {"ok": False, "mode": "local", "key_missing": False, "reply": f"Invalid math expression: {exc}"}

        # Route to AI provider
        provider = (provider_override or self.llm_provider or "gemini").strip().lower()
        if provider == "gemini":
            key = self.get_gemini_api_key()
            if not key:
                return {
                    "ok": False,
                    "mode": "gemini",
                    "key_missing": True,
                    "reply": (
                        "Gemini API key not set. Add GEMINI_API_KEY in .env or enter a session key in Settings "
                        "to enable Gemini AI responses. Local commands (help, status, plugins, memory, calc) "
                        "work without any key."
                    ),
                }
            try:
                return {"ok": True, "mode": "gemini", "key_missing": False, "reply": self._call_gemini(cmd, key)}
            except Exception as exc:
                return {"ok": False, "mode": "gemini", "key_missing": False, "reply": f"Gemini request failed: {exc}"}

        if provider == "openai":
            key = self.get_openai_api_key()
            if not key:
                return {
                    "ok": False,
                    "mode": "openai",
                    "key_missing": True,
                    "reply": (
                        "OpenAI API key not set. Add OPENAI_API_KEY in .env or enter a session key in Settings "
                        "to enable OpenAI responses."
                    ),
                }
            try:
                return {"ok": True, "mode": "openai", "key_missing": False, "reply": self._call_openai(cmd, key)}
            except Exception as exc:
                return {"ok": False, "mode": "openai", "key_missing": False, "reply": f"OpenAI request failed: {exc}"}

        if provider == "ollama":
            try:
                return {"ok": True, "mode": "ollama", "key_missing": False, "reply": self._call_ollama(cmd)}
            except Exception as exc:
                return {
                    "ok": False,
                    "mode": "ollama",
                    "key_missing": False,
                    "reply": f"Ollama unreachable at {self.ollama_url} ({exc}). Ensure Ollama is running.",
                }

        return {"ok": False, "mode": provider, "key_missing": False, "reply": f"Unknown LLM provider: {provider}"}


def create_app() -> FastAPI:
    state = JarvisWebState()
    app = FastAPI(title="JARVIS Command Center", version="2.0.0")
    app.state.jarvis = state

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_path = STATIC_DIR / "command_center.html"
        if not html_path.exists():
            return HTMLResponse("<h1>JARVIS Command Center</h1><p>Frontend asset missing.</p>", status_code=500)
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    async def health() -> JSONResponse:
        return JSONResponse({"status": "ok", "service": "jarvis-command-center", "uptime": int(time.time() - START_TIME)})

    @app.get("/api/status")
    async def status() -> JSONResponse:
        return JSONResponse(state.get_status_payload())

    @app.get("/api/telemetry")
    async def telemetry() -> JSONResponse:
        return JSONResponse(state.get_telemetry())

    @app.post("/api/command")
    async def run_command(payload: CommandRequest) -> JSONResponse:
        result = await asyncio.to_thread(state.execute_command, payload.command, payload.provider)
        entry = {
            "command": payload.command,
            "reply": result["reply"],
            "mode": result["mode"],
            "ok": result["ok"],
            "key_missing": result.get("key_missing", False),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        state.command_history.append(entry)
        if len(state.command_history) > 100:
            state.command_history = state.command_history[-100:]
        state._log(f"CMD [{result['mode']}]: {payload.command[:60]}")
        return JSONResponse(entry)

    @app.get("/api/history")
    async def history() -> JSONResponse:
        return JSONResponse({"history": state.command_history[-30:]})

    @app.get("/api/plugins")
    async def list_plugins() -> JSONResponse:
        return JSONResponse({"plugins": state.registry.list_for_ui()})

    @app.post("/api/plugins/{plugin_name}/toggle")
    async def toggle_plugin(plugin_name: str) -> JSONResponse:
        if not state.registry.has(plugin_name):
            raise HTTPException(status_code=404, detail=f"Plugin '{plugin_name}' not found")
        new_val = not get_plugin_enabled(plugin_name)
        save_plugin_enabled(plugin_name, new_val)
        state._log(f"Plugin '{plugin_name}' set to {'enabled' if new_val else 'disabled'}")
        return JSONResponse({"name": plugin_name, "enabled": new_val})

    @app.get("/api/memory")
    async def get_memory() -> JSONResponse:
        return JSONResponse({"memory": load_memory()})

    @app.post("/api/memory")
    async def upsert_memory(payload: MemoryUpsertRequest) -> JSONResponse:
        cat = payload.category.strip().lower()
        allowed = {"identity", "preferences", "projects", "relationships", "wishes", "notes"}
        if cat not in allowed:
            cat = "notes"
        update_memory({cat: {payload.key.strip(): payload.value.strip()}})
        state._log(f"Memory updated: [{cat}] {payload.key.strip()}")
        return JSONResponse({"ok": True, "memory": load_memory()})

    @app.delete("/api/memory/{category}/{key}")
    async def delete_memory(category: str, key: str) -> JSONResponse:
        mem = load_memory()
        if category in mem and isinstance(mem[category], dict) and key in mem[category]:
            del mem[category][key]
            save_memory(mem)
            state._log(f"Memory deleted: [{category}] {key}")
            return JSONResponse({"ok": True})
        raise HTTPException(status_code=404, detail="Memory entry not found")

    @app.post("/api/settings")
    async def update_settings(payload: SettingsUpdateRequest) -> JSONResponse:
        if payload.llm_provider:
            state.llm_provider = payload.llm_provider.strip().lower()
        if payload.gemini_api_key is not None:
            state.runtime_keys["gemini"] = payload.gemini_api_key.strip()
        if payload.openai_api_key is not None:
            state.runtime_keys["openai"] = payload.openai_api_key.strip()
        if payload.ollama_url:
            state.ollama_url = payload.ollama_url.strip().rstrip("/")
        if payload.ollama_model:
            state.ollama_model = payload.ollama_model.strip()
        state._log(f"Runtime settings updated (provider={state.llm_provider})")
        return JSONResponse(state.get_status_payload())

    @app.get("/api/files")
    async def list_files() -> JSONResponse:
        files = []
        for f in sorted(
            (p for p in UPLOADS_DIR.iterdir() if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ):
            files.append({"name": f.name, "size": f.stat().st_size})
        return JSONResponse({"files": files})

    @app.post("/api/upload")
    async def upload_file(file: UploadFile = File(...)) -> JSONResponse:
        safe = _safe_filename(file.filename or "upload.bin")
        dest = UPLOADS_DIR / safe
        content = await file.read()
        if len(content) > 50 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="File exceeds 50 MB limit")
        dest.write_bytes(content)
        state._log(f"File uploaded: {safe} ({len(content)} bytes)")
        return JSONResponse({"ok": True, "name": safe, "size": len(content)})

    @app.get("/api/files/{filename}")
    async def download_file(filename: str) -> FileResponse:
        safe = _safe_filename(filename)
        path = UPLOADS_DIR / safe
        if not path.exists() or not path.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(str(path), filename=safe)

    @app.get("/api/logs")
    async def get_logs() -> JSONResponse:
        return JSONResponse({"logs": state.logs[-60:]})

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(websocket: WebSocket) -> None:
        await websocket.accept()
        state._ws_clients.add(websocket)
        try:
            while True:
                await websocket.send_json(state.get_telemetry())
                await asyncio.sleep(2.0)
        except WebSocketDisconnect:
            pass
        finally:
            state._ws_clients.discard(websocket)

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.getenv("PORT", "3000"))
    host = os.getenv("HOST", "0.0.0.0")
    print(f"[JARVIS] Starting Web Command Center on http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")
