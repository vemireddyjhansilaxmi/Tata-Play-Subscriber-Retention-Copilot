 
import os
import time
import requests
import mock_llm
from dotenv import load_dotenv

load_dotenv()

MODEL = "openai/gpt-4o-mini"

# Use mock by default. Set LLM_MODE=live for a real API.
LLM_MODE = os.getenv("LLM_MODE", "mock").lower()


def call_llm(messages, max_tokens=300, max_retries=3, url=None, headers=None):
    """
    Send a request to the mock or live LLM.
    Retry HTTP 429 errors up to 3 times.
    """

    api_key = os.getenv("OPENROUTER_API_KEY", "mock-api-key")

    request_headers = headers or {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens
    }

    request_url = url or "https://openrouter.ai/api/v1/chat/completions"

    if LLM_MODE == "live":
        post_function = requests.post
    else:
        post_function = mock_llm.post

    for attempt in range(max_retries + 1):

        try:
            response = post_function(
                request_url,
                headers=request_headers,
                json=payload,
                timeout=30
            )

            if response.status_code == 429:
                if attempt < max_retries:
                    wait_time = 0.05 * (2 ** attempt)
                    time.sleep(wait_time)
                    continue

                raise RuntimeError(
                    "Rate limit exceeded after 3 retries."
                )

            if response.status_code != 200:
                raise RuntimeError(
                    f"LLM API error: {response.status_code} - "
                    f"{response.text}"
                )

            result = response.json()
            choice = result["choices"][0]

            answer = choice["message"]["content"]

            if choice.get("finish_reason") == "length":
                print("Warning: Response was cut off due to token limit.")

            return answer

        except requests.exceptions.RequestException as error:
            raise RuntimeError(
                f"Unable to connect to LLM API: {error}"
            ) from error

    raise RuntimeError("LLM request failed.")
