
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import mock_llm

URL = mock_llm.URL

payload = {
    "model": "openai/gpt-4o-mini",
    "messages": [
        {"role": "user", "content": "Hello"}
    ],
    "max_tokens": 300
}

headers = {
    "Authorization": "Bearer mock-api-key",
    "Content-Type": "application/json"
}


# TEST 1: Missing authorization header
print("\nTEST 1: 401 Unauthorized")

mock_llm.reset()

response = mock_llm.post(
    URL,
    headers={},
    json=payload
)

print("Status code:", response.status_code)
print("Response:", response.text)

assert response.status_code == 401
print("TEST 1 PASSED")


# TEST 2: Incorrect URL
print("\nTEST 2: 404 Not Found")

mock_llm.reset()

response = mock_llm.post(
    "https://wrong-url.com",
    headers=headers,
    json=payload
)

print("Status code:", response.status_code)
print("Response:", response.text)

assert response.status_code == 404
print("TEST 2 PASSED")


# TEST 3: Rate limiting
print("\nTEST 3: Rate limiting")

mock_llm.reset()

success_count = 0
rate_limit_count = 0

for i in range(33):

    response = mock_llm.post(
        URL,
        headers=headers,
        json=payload
    )

    if response.status_code == 200:
        success_count += 1

    elif response.status_code == 429:
        rate_limit_count += 1

print("Total calls:", 33)
print("Successful calls:", success_count)
print("Rate-limited calls:", rate_limit_count)

assert success_count == 30
assert rate_limit_count == 3

print("TEST 3 PASSED")

print("\nALL ERROR-HANDLING TESTS PASSED!")
