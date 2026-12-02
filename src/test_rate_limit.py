
import mock_llm
from reliable_llm_client import call_llm

mock_llm.reset()

messages = [
    {"role": "user", "content": "Hello"}
]

success_count = 0

for i in range(30):
    response = call_llm(messages)
    success_count += 1

print("Successful calls:", success_count)
print("Total mock calls including retries:", mock_llm._state["calls"])

