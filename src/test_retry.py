
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import mock_llm
from reliable_llm_client import call_llm

# Reset mock call counter
mock_llm.reset()

headers = {
    "Authorization": "Bearer mock-api-key",
    "Content-Type": "application/json"
}

payload = {
    "model": "openai/gpt-4o-mini",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 300
}

# Make 8 successful calls first.
# The 9th call will receive HTTP 429.
for i in range(8):
    response = mock_llm.post(
        mock_llm.URL,
        headers=headers,
        json=payload
    )

    assert response.status_code == 200

print("First 8 calls completed successfully.")

# This call encounters 429, waits, retries, and succeeds.
messages = [
    {"role": "user", "content": "Hello, mock LLM!"}
]

result = call_llm(messages)

print("LLM response:", result)
print("Total mock calls:", mock_llm._state["calls"])

assert mock_llm._state["calls"] == 10

print("AUTOMATIC RETRY TEST PASSED!")

