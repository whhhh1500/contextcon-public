"""Meko Cloud client: REST for datapacks/KB upload, MCP for memory/search/conversations.

Loads MEKO_API_KEY from .meko.env or the environment. Never prints the key.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT / ".meko.env"
MCP_URL = "https://mcp.mekodata.ai/mcp"
REST_BASE = "https://api.mekodata.ai/api/v1"
USER_AGENT = "contextcon-harness/0.1"


def load_meko_key() -> str:
    if os.environ.get("MEKO_API_KEY"):
        return os.environ["MEKO_API_KEY"].strip()
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "MEKO_API_KEY":
                return v.strip().strip('"').strip("'")
    raise RuntimeError("MEKO_API_KEY not found in env or .meko.env")


class MekoQuotaError(RuntimeError):
    """Meko returned an in-band quota/limit error (e.g. free_tier_limit_reached).

    Raised instead of returning the error dict as if it were a search result."""

    def __init__(self, tool: str, payload: Any) -> None:
        self.tool = tool
        self.payload = payload
        super().__init__(f"Meko quota error from {tool}: {json.dumps(payload, ensure_ascii=False)[:500]}")


QUOTA_LOG = ROOT / "meko_quota_errors.log"
_QUOTA_MARKERS = ("free_tier_limit", "limit_reached", "quota", "rate_limit", "rate limit", "upgrade to", "insufficient_credits", "usage limit")


def _find_quota_error(obj: Any) -> Any:
    """Return the offending dict/str if a tool result is really a quota/limit error, else None."""
    if isinstance(obj, dict):
        err = obj.get("error") or obj.get("error_code") or obj.get("code")
        detail = obj.get("detail") or obj.get("message") or ""
        blob = f"{err} {detail}".lower() if (err or detail) else ""
        if blob and any(m in blob for m in _QUOTA_MARKERS):
            return obj
        if obj.get("tier") and (obj.get("limit") is not None) and (obj.get("count") is not None):
            return obj
        for k in ("text", "data", "result"):
            v = obj.get(k)
            if isinstance(v, (dict, str)):
                hit = _find_quota_error(v)
                if hit is not None:
                    return hit
    elif isinstance(obj, str):
        low = obj.lower()
        if len(obj) < 2000 and any(m in low for m in ("free_tier_limit", "limit_reached", "quota exceeded", "upgrade to standard")):
            return obj
    return None


def _log_quota(tool: str, payload: Any) -> None:
    try:
        with open(QUOTA_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tool": tool, "payload": payload}, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _auth_headers(key: str, extra: dict | None = None) -> dict:
    h = {
        "Authorization": f"Bearer {key}",
        "User-Agent": USER_AGENT,
    }
    if extra:
        h.update(extra)
    return h


class MekoClient:
    def __init__(self, key: str | None = None) -> None:
        self.key = key or load_meko_key()
        self.session = requests.Session()
        self.mcp_session_id: str | None = None
        self._rpc_id = 0
        self.protocol_version = "2025-03-26"
        self._initialized = False

    # ----- REST -----
    def rest(self, method: str, path: str, **kwargs) -> Any:
        url = path if path.startswith("http") else REST_BASE + path
        headers = _auth_headers(self.key, kwargs.pop("headers", None))
        r = self.session.request(method, url, headers=headers, timeout=60, **kwargs)
        if r.status_code == 429:
            wait = int(r.headers.get("Retry-After") or 60)
            time.sleep(min(wait, 90))
            r = self.session.request(method, url, headers=headers, timeout=60, **kwargs)
        try:
            body = r.json()
        except Exception:
            body = {"raw": r.text[:1000]}
        if r.status_code >= 400:
            err = body.get("error") if isinstance(body, dict) else body
            raise RuntimeError(f"REST {method} {path} -> {r.status_code}: {err}")
        return body

    def datapack_list(self, limit: int = 100) -> list[dict]:
        body = self.rest("GET", f"/datapacks?limit={limit}")
        data = body.get("data") if isinstance(body, dict) else body
        if isinstance(data, dict) and "items" in data:
            return data["items"]
        if isinstance(data, list):
            return data
        return []

    def datapack_create(self, name: str, description: str = "") -> dict:
        body = {"name": name}
        if description:
            body["description"] = description
        try:
            resp = self.rest("POST", "/datapacks", json=body)
        except RuntimeError as e:
            if "already exists" in str(e).lower() or "CONFLICT" in str(e):
                for item in self.datapack_list():
                    if item.get("datapack_name") == name or item.get("name") == name:
                        return item
            raise
        data = resp.get("data") if isinstance(resp, dict) else resp
        return data if isinstance(data, dict) else {"raw": data}

    def ensure_datapack(self, name: str, description: str = "") -> str:
        for item in self.datapack_list():
            if item.get("datapack_name") == name or item.get("name") == name:
                return item.get("datapack_id") or item.get("id")
        created = self.datapack_create(name, description)
        return created.get("datapack_id") or created.get("id")

    def upload_knowledge_file(self, datapack_id: str, filename: str, content: bytes, timeout_s: int = 120) -> dict:
        sha = hashlib.sha256(content).hexdigest()
        body = self.rest(
            "POST",
            f"/datapacks/{datapack_id}/knowledge-bases/upload-url",
            json={"filename": filename, "size": len(content), "content_hash": sha},
        )
        data = body.get("data") if isinstance(body, dict) else body
        if not isinstance(data, dict):
            raise RuntimeError(f"unexpected upload-url response: {body}")
        status_url = data.get("status_url")
        if not data.get("already_uploaded"):
            url = data["url"]
            fields = data.get("fields") or {}
            files = {"file": (filename, content)}
            # storage POST must not send the API key
            r = self.session.post(url, data=fields, files=files, timeout=120)
            if r.status_code >= 400:
                raise RuntimeError(f"storage POST {r.status_code}: {r.text[:400]}")
        # poll
        key = data.get("key")
        t0 = time.time()
        last = {}
        while time.time() - t0 < timeout_s:
            if status_url:
                last = self.rest("GET", status_url)
            else:
                from urllib.parse import quote
                last = self.rest(
                    "GET",
                    f"/datapacks/{datapack_id}/knowledge-bases/document-status?document_key={quote(key, safe='')}",
                )
            st = (last.get("data") or last).get("state") if isinstance(last, dict) else None
            if st in {"completed", "failed", "abandoned", "oversized"}:
                return last.get("data") if isinstance(last, dict) else last
            time.sleep(1.5)
        raise TimeoutError(f"KB index timeout after {timeout_s}s: {last}")

    # ----- MCP -----
    def _next_id(self) -> int:
        self._rpc_id += 1
        return self._rpc_id

    @staticmethod
    def _json_loads_lenient(s: str) -> Any:
        s = (s or "").strip()
        if not s:
            raise json.JSONDecodeError("empty", s, 0)
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            try:
                obj, _ = json.JSONDecoder().raw_decode(s)
                return obj
            except Exception:
                # join-retry handled by caller; re-raise original-style error
                raise

    def _parse_rpc(self, r: requests.Response) -> Any:
        ctype = (r.headers.get("Content-Type") or "").lower()
        # SSE responses come without a charset, so requests decodes them as ISO-8859-1; decode as UTF-8
        # ourselves and split on "\n" only (str.splitlines also splits on \x85/\u2028 inside JSON strings,
        # which produced the "MCP SSE JSON truncated" errors in v6/v7).
        try:
            text = r.content.decode("utf-8") if r.content else ""
        except UnicodeDecodeError:
            text = r.text or ""
        if "text/event-stream" in ctype or text.lstrip().startswith("event:") or text.lstrip().startswith("data:"):
            parts: list[str] = []
            for line in text.replace("\r\n", "\n").split("\n"):
                if line.startswith("data:"):
                    chunk = line[5:].lstrip()
                    if chunk and chunk != "[DONE]":
                        parts.append(chunk)
            if not parts:
                raise RuntimeError(f"empty SSE: {text[:400]}")
            obj = None
            last_err: Exception | None = None
            # Prefer a complete object on a single SSE data line (last valid wins).
            for part in parts:
                try:
                    obj = self._json_loads_lenient(part)
                except Exception as e:
                    last_err = e
            if obj is None and len(parts) > 1:
                try:
                    obj = self._json_loads_lenient("".join(parts))
                except Exception as e:
                    last_err = e
            if obj is None:
                raise RuntimeError(f"MCP SSE JSON truncated: {last_err}")
        else:
            try:
                obj = r.json()
            except Exception:
                obj = self._json_loads_lenient(text)
        if isinstance(obj, dict) and obj.get("error"):
            raise RuntimeError(f"MCP error: {obj['error']}")
        if isinstance(obj, dict) and "result" in obj:
            return obj["result"]
        return obj

    def mcp_raw(self, payload: dict, notification: bool = False) -> Any:
        headers = _auth_headers(
            self.key,
            {
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            },
        )
        if self.mcp_session_id:
            headers["Mcp-Session-Id"] = self.mcp_session_id
        if self._initialized:
            headers["MCP-Protocol-Version"] = self.protocol_version
        r = self.session.post(MCP_URL, headers=headers, json=payload, timeout=120)
        if r.status_code == 429:
            time.sleep(int(r.headers.get("Retry-After") or 30))
            r = self.session.post(MCP_URL, headers=headers, json=payload, timeout=120)
        sid = r.headers.get("Mcp-Session-Id") or r.headers.get("mcp-session-id")
        if sid:
            self.mcp_session_id = sid
        if r.status_code in (402, 429) or (r.status_code >= 400 and _find_quota_error(r.text[:1999]) is not None):
            _log_quota(str(payload.get("params", {}).get("name") or payload.get("method")), {"http": r.status_code, "body": r.text[:500]})
            raise MekoQuotaError(str(payload.get("params", {}).get("name") or payload.get("method")), {"http": r.status_code, "body": r.text[:500]})
        if r.status_code >= 400:
            raise RuntimeError(f"MCP HTTP {r.status_code}: {r.text[:500]}")
        if notification or r.status_code == 202 or not r.content:
            return None
        return self._parse_rpc(r)

    def initialize(self) -> Any:
        result = self.mcp_raw(
            {
                "jsonrpc": "2.0",
                "id": self._next_id(),
                "method": "initialize",
                "params": {
                    "protocolVersion": self.protocol_version,
                    "capabilities": {},
                    "clientInfo": {"name": "contextcon-harness", "version": "0.1"},
                },
            }
        )
        if isinstance(result, dict) and result.get("protocolVersion"):
            self.protocol_version = result["protocolVersion"]
        self._initialized = True
        self.mcp_raw({"jsonrpc": "2.0", "method": "notifications/initialized"}, notification=True)
        return result

    def call_tool(self, name: str, arguments: dict | None = None, retries: int = 3) -> Any:
        """Call an MCP tool; raise MekoQuotaError if the answer is an in-band quota/limit error."""
        res = self._call_tool_raw(name, arguments, retries)
        bad = _find_quota_error(res)
        if bad is not None:
            _log_quota(name, bad)
            raise MekoQuotaError(name, bad)
        return res

    def _call_tool_raw(self, name: str, arguments: dict | None = None, retries: int = 3) -> Any:
        if not self._initialized:
            self.initialize()
        arguments = dict(arguments or {})
        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                result = self.mcp_raw(
                    {
                        "jsonrpc": "2.0",
                        "id": self._next_id(),
                        "method": "tools/call",
                        "params": {"name": name, "arguments": arguments},
                    }
                )
            except MekoQuotaError:
                raise
            except Exception as e:
                last_err = e
                msg = str(e).lower()
                if attempt + 1 < retries and ("truncated" in msg or "unterminated" in msg or "json" in msg or "429" in msg):
                    if "limit" in arguments and isinstance(arguments["limit"], int) and arguments["limit"] > 3:
                        arguments["limit"] = max(3, arguments["limit"] // 2)
                    time.sleep(0.8 * (attempt + 1))
                    continue
                raise
            if isinstance(result, dict) and result.get("isError"):
                bad = _find_quota_error(json.dumps(result)[:1999]) or _find_quota_error(result)
                if bad is not None:
                    _log_quota(name, result)
                    raise MekoQuotaError(name, result)
                raise RuntimeError(f"tool {name} isError: {result}")
            if isinstance(result, dict) and "content" in result:
                texts = []
                for c in result["content"] or []:
                    if isinstance(c, dict) and c.get("type") in (None, "text"):
                        texts.append(c.get("text") or "")
                blob = "\n".join(texts).strip()
                if not blob:
                    return result
                try:
                    return json.loads(blob)
                except json.JSONDecodeError:
                    try:
                        obj, _ = json.JSONDecoder().raw_decode(blob)
                        return obj
                    except Exception:
                        if attempt + 1 < retries and "limit" in arguments and isinstance(arguments["limit"], int) and arguments["limit"] > 3:
                            arguments["limit"] = max(3, arguments["limit"] // 2)
                            time.sleep(0.8 * (attempt + 1))
                            last_err = json.JSONDecodeError("tool content truncated", blob, 0)
                            continue
                        return {"text": blob, "raw": result}
            return result
        if last_err:
            raise last_err
        raise RuntimeError(f"tool {name} failed after retries")

    def conversation_create(self, datapack_id: str, title: str, agent_id: str = "planner") -> str:
        res = self.call_tool(
            "conversation_create",
            {"datapack_id": datapack_id, "title": title[:200], "agent_id": agent_id},
        )
        if isinstance(res, dict):
            return res.get("conversation_id") or res.get("id") or (res.get("data") or {}).get("conversation_id") or json.dumps(res)
        return str(res)

    def conversation_add_message(
        self,
        datapack_id: str,
        conversation_id: str,
        input_text: str,
        output_text: str,
        agent_id: str,
        reasoning: str = "",
    ) -> Any:
        args = {
            "datapack_id": datapack_id,
            "conversation_id": conversation_id,
            "input": input_text[:8000],
            "output": output_text[:8000],
            "agent_id": agent_id,
        }
        if reasoning:
            args["reasoning"] = reasoning[:4000]
        return self.call_tool("conversation_add_message", args)

    def track_token_usage(
        self,
        datapack_id: str,
        conversation_id: str,
        name: str,
        input_tokens: int,
        output_tokens: int,
        model: str,
    ) -> Any:
        return self.call_tool(
            "track_token_usage",
            {
                "datapack_id": datapack_id,
                "conversation_id": conversation_id,
                "name": name,
                "input_tokens": int(input_tokens),
                "output_tokens": int(output_tokens),
                "total_tokens": int(input_tokens) + int(output_tokens),
                "model": model,
            },
        )

    def memory_add(self, datapack_id: str, text: str, conversation_id: str, agent_id: str = "researcher") -> Any:
        return self.call_tool(
            "memory_add",
            {
                "datapack_id": datapack_id,
                "text": text,
                "conversation_id": conversation_id,
                "agent_id": agent_id,
            },
        )

    def memory_search(
        self, datapack_id: str, query: str, conversation_id: str, agent_id: str = "answerer", limit: int = 8
    ) -> Any:
        return self.call_tool(
            "memory_search",
            {
                "datapack_id": datapack_id,
                "query": query,
                "conversation_id": conversation_id,
                "agent_id": agent_id,
                "limit": limit,
            },
        )

    def knowledgebase_search(
        self, datapack_id: str, query: str, conversation_id: str, agent_id: str = "researcher", limit: int = 8
    ) -> Any:
        return self.call_tool(
            "knowledgebase_search",
            {
                "datapack_id": datapack_id,
                "query": query,
                "conversation_id": conversation_id,
                "agent_id": agent_id,
                "limit": limit,
            },
        )

    def context_search(
        self, datapack_id: str, query: str, conversation_id: str, agent_id: str = "planner", limit: int = 8
    ) -> Any:
        return self.call_tool(
            "context_search",
            {
                "datapack_id": datapack_id,
                "query": query,
                "conversation_id": conversation_id,
                "agent_id": agent_id,
                "limit": limit,
            },
        )


def format_search_hits(result: Any, max_chars: int = 2500) -> str:
    """Flatten a Meko search response into prompt text."""
    if result is None:
        return "[no results]"
    if isinstance(result, str):
        return result[:max_chars]
    chunks: list[str] = []

    def walk(obj: Any, prefix: str = "") -> None:
        if isinstance(obj, dict):
            # common shapes
            text = obj.get("text") or obj.get("chunk_text") or obj.get("content") or obj.get("chunk") or obj.get("memory") or obj.get("snippet") or obj.get("body")
            title = obj.get("title") or obj.get("document_name") or obj.get("filename") or obj.get("source")
            score = obj.get("score") or obj.get("raw_similarity_score")
            if text:
                head = f"[{title}] " if title else ""
                sc = f" (score={score})" if score is not None else ""
                chunks.append(f"{head}{text}{sc}")
                return
            for k in ("results", "memory", "knowledge_base", "conversation", "items", "hits", "data"):
                if k in obj:
                    walk(obj[k], k)
            if not any(k in obj for k in ("results", "memory", "knowledge_base", "conversation", "items", "hits", "data")):
                # compact dump of leftover keys
                interesting = {k: v for k, v in obj.items() if k not in {"raw"} and v not in (None, "", [], {})}
                if interesting and len(json.dumps(interesting, ensure_ascii=False)) < 800:
                    chunks.append(json.dumps(interesting, ensure_ascii=False))
        elif isinstance(obj, list):
            for it in obj:
                walk(it, prefix)
        elif obj not in (None, ""):
            chunks.append(str(obj))

    walk(result)
    text = "\n---\n".join(chunks) if chunks else json.dumps(result, ensure_ascii=False)[:max_chars]
    return text[:max_chars]
