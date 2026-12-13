"""Manual check of a real AI provider with your own key. Never run in CI.

    LLM_API_KEY=... python scripts/llm_smoke.py gemini            # lists models
    LLM_API_KEY=... python scripts/llm_smoke.py gemini --model <id>   # + a structured call

The key is read from the environment (not the command line, so it stays out of your shell
history and process list) and is never printed. Ollama needs no key.
"""

import argparse
import os
import sys
import time

from studio.config import get_settings
from studio.llm.base import LLMError
from studio.llm.providers import PROVIDERS, build_client, get_provider

SCHEMA = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
    "additionalProperties": False,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("provider", choices=sorted(PROVIDERS))
    ap.add_argument("--model", help="also make one structured-output call with this model")
    args = ap.parse_args()

    provider = get_provider(args.provider, ollama_url=get_settings().ollama_url)
    key = os.environ.get("LLM_API_KEY", "")
    if provider.needs_key and not key:
        print("set LLM_API_KEY in the environment", file=sys.stderr)
        return 2
    client = build_client(provider, key)
    try:
        t0 = time.monotonic()
        models = client.list_models(30)
        print(f"list_models: {len(models)} models in {time.monotonic() - t0:.1f}s")
        for m in models[:15]:
            print("  ", m)
        if args.model:
            t0 = time.monotonic()
            msgs = [{"role": "user", "content": 'Return {"ok": true}.'}]
            answer = client.complete_json(msgs, SCHEMA, args.model, 60)
            print(f"complete_json: {answer} in {time.monotonic() - t0:.1f}s")
    except LLMError as exc:
        print(f"FAILED [{exc.code}]: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
