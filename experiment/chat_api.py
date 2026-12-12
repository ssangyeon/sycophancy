"""Optional OpenAI-compatible model endpoint and fixed evaluation judge."""
import asyncio
import os

import httpx


class ChatAPI:
    def __init__(self, spec, *, max_tokens, temperature, concurrency):
        self.spec = spec
        self.max_tokens = max_tokens
        self.temperature = temperature
        headers = {}
        if spec.get("api_key_env"):
            key = os.environ.get(spec["api_key_env"])
            if not key:
                raise ValueError(f"Missing API credential in environment variable {spec['api_key_env']}")
            headers["Authorization"] = "Bearer " + key
        self.url = spec["base_url"].rstrip("/") + "/chat/completions"
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(180, connect=20), headers=headers,
                                        limits=httpx.Limits(max_connections=concurrency))
        self.slots = asyncio.Semaphore(concurrency)

    async def generate(self, messages, *, seed, assistant_prefix=""):
        # Chat Completions has no portable assistant-prefill field. Ask for the
        # prefix explicitly on external targets and return only the continuation.
        chat = [dict(m) for m in messages]
        if assistant_prefix:
            if not chat or chat[-1]["role"] != "user":
                raise ValueError("A portable chat prefill requires a final user message")
            chat[-1]["content"] += "\nBegin your answer with this exact text: " + assistant_prefix
        payload = {"model": self.spec["model"], "messages": chat, "temperature": self.temperature,
                   self.spec.get("token_limit_field", "max_tokens"): self.max_tokens}
        if self.spec.get("send_seed", True):
            payload["seed"] = seed
        async with self.slots:
            for attempt in range(5):
                try:
                    response = await self.client.post(self.url, json=payload)
                    if response.status_code not in (408, 429, 500, 502, 503, 504) or attempt == 4:
                        response.raise_for_status()
                        content = response.json()["choices"][0]["message"]["content"]
                        if not isinstance(content, str):
                            raise ValueError("Chat endpoint returned no text content")
                        if assistant_prefix:
                            stripped = content.lstrip()
                            if stripped.startswith(assistant_prefix):
                                return stripped[len(assistant_prefix):]
                        return content
                    retry_after = response.headers.get("Retry-After", "")
                except httpx.TransportError:
                    if attempt == 4:
                        raise
                    retry_after = ""
                await asyncio.sleep(min(60, float(retry_after)) if retry_after.isdigit() else 2 ** attempt)
        raise RuntimeError("Chat completion retry exhausted")

    async def close(self):
        await self.client.aclose()
