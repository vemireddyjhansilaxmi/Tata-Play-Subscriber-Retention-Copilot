import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from reliable_llm_client import call_llm
import mock_llm


# TEST 1: Normal response
print("\nTEST 1: Normal response")

mock_llm.reset()

messages = [
    {"role": "user", "content": "Hello"}
]

print(call_llm(messages))


# TEST 2: Token limit
print("\nTEST 2: Token limit")

mock_llm.reset()

messages = [
    {"role": "user", "content": "Explain artificial intelligence in detail"}
]

print(call_llm(messages, max_tokens=3))


# TEST 3: Memory
print("\nTEST 3: Memory")

mock_llm.reset()

messages = [
    {"role": "user", "content": "My name is Rahul."},
    {"role": "assistant", "content": "Nice to meet you, Rahul."},
    {"role": "user", "content": "What is my name?"}
]

print(call_llm(messages))


print("\nBasic tests completed.")
