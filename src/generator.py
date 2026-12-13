import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

PROVIDER_ORDER = ["Groq", "Gemini", "Mistral", "OpenRouter"]
MIN_RERANK_SCORE = -6.5
REFUSAL_MSG = "I cannot find the answer to this in the provided documents."


class GroundedGenerator:
    def __init__(self, min_rerank_score: float = MIN_RERANK_SCORE):
        self.min_rerank_score = min_rerank_score
        self.providers = self._init_providers()
        if not self.providers:
            raise RuntimeError("No API keys found in .env. Add at least one provider key.")

    def _init_providers(self) -> list[dict]:
        """Register every provider with an API key in .env, configured to fail fast."""
        available = {}

        if os.environ.get("GEMINI_API_KEY"):
            gemini_http = types.HttpOptions(
                timeout=15_000,
                retry_options=types.HttpRetryOptions(attempts=1),
            )
            available["Gemini"] = {
                "name": "Gemini",
                "type": "gemini",
                "model": "gemini-3.5-flash-lite",
                "client": genai.Client(http_options=gemini_http),
            }

        openai_compatible = [
            ("Groq", "GROQ_API_KEY", "https://api.groq.com/openai/v1", "openai/gpt-oss-20b"),
            ("OpenRouter", "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1", "google/gemma-4-26b-a4b-it:free"),
            ("Mistral", "MISTRAL_API_KEY", "https://api.mistral.ai/v1", "mistral-small-latest"),
        ]

        for name, env_var, base_url, model in openai_compatible:
            api_key = os.environ.get(env_var)
            if api_key:
                available[name] = {
                    "name": name,
                    "type": "openai",
                    "model": model,
                    "client": OpenAI(
                        api_key=api_key,
                        base_url=base_url,
                        timeout=15.0,
                        max_retries=0,
                    ),
                }

        providers = [available[name] for name in PROVIDER_ORDER if name in available]
        print(f"[RAGAsur] Active failover chain: {' -> '.join(p['name'] for p in providers)}")
        return providers

    def _build_prompt(self, query: str, hits: list[dict]) -> str:
        blocks = []
        for item in hits:
            c = item["chunk"]
            pages = ", ".join(str(p) for p in c["pages"])
            blocks.append(f"[{c['source']} | Chunk {c['chunk_id']} | Pages {pages}]\n{c['text']}")

        context_str = "\n\n".join(blocks)
        return f"""You are a precise technical research assistant.
Answer the user's question using ONLY the provided context chunks below.

Rules:
1. Every factual claim must include an inline citation matching the source tag, e.g. [AI_Ml_paper1.pdf | Chunk 2 | Pages 1, 2].
2. If the provided context does not contain enough information, reply ONLY with: "{REFUSAL_MSG}"
3. Never use outside knowledge or guess missing details.

Context:
{context_str}

Question: {query}
Answer:"""

    def generate(
        self,
        query: str,
        reranked_hits: list[dict],
        preferred_provider: str | None = None,
    ) -> tuple[str, bool, str]:
        """Return (answer_text, llm_was_called, provider_used). Fails over immediately on errors."""
        if not reranked_hits or reranked_hits[0]["rerank_score"] < self.min_rerank_score:
            return REFUSAL_MSG, False, "Confidence Gate"

        prompt = self._build_prompt(query, reranked_hits)

        chain = list(self.providers)
        if preferred_provider:
            chain.sort(key=lambda p: p["name"] != preferred_provider)

        errors = []
        for idx, provider in enumerate(chain):
            try:
                if provider["type"] == "gemini":
                    resp = provider["client"].models.generate_content(
                        model=provider["model"],
                        contents=prompt,
                    )
                    return resp.text.strip(), True, provider["name"]
                else:
                    resp = provider["client"].chat.completions.create(
                        model=provider["model"],
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.1,
                    )
                    return resp.choices[0].message.content.strip(), True, provider["name"]
            except Exception as e:
                err_msg = f"{provider['name']}: {type(e).__name__} ({str(e)[:100]})"
                errors.append(err_msg)
                next_name = chain[idx + 1]["name"] if idx + 1 < len(chain) else "none"
                print(f"[Failover] {err_msg} -> switching to {next_name}")
                continue

        return f"All LLM providers failed ({'; '.join(errors)}). Please retry shortly.", False, "Failed"