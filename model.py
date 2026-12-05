import time
import requests


def generate(
    messages: list[dict[str, str]],
    model: str = "qwen2.5:3b",
    # Use the numeric loopback address because some proxy DNS setups rewrite
    # "localhost" to a fake IP (for example 198.18.x.x).
    base_url: str = "http://127.0.0.1:11434",
    temperature: float = 0.0,
    timeout: int = 120
) -> dict:
    """Generate a response using the Ollama API."""

    start = time.perf_counter()

    response = requests.post(
        f"{base_url.rstrip('/')}/api/chat",
        json={
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature
            }
        },
        timeout=timeout
    )

    response.raise_for_status()
    latency = time.perf_counter() - start
    result = response.json()

    return {
        "model": model,
        "text": result["message"]["content"],
        "latency": latency,
        "prompt_tokens": result.get("prompt_eval_count"),
        "generated_tokens": result.get("eval_count")
    }
