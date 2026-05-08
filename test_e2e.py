"""End-to-end test for multi-agent system."""

import sys

print("=== Testing Router Agent ===")

from src.diagnostic_rag.agents.router_agent import RouterAgent

router = RouterAgent()

test_cases = [
    ("hi", False, "greeting"),
    ("hello there", False, "greeting"),
    ("I have a headache", True, "medical"),
    ("my chest hurts", True, "medical"),
    ("what is diabetes", True, "medical"),
    ("thanks", False, "no_medical"),
    ("ok bye", False, "no_medical"),
    ("I feel nauseous and dizzy", True, "medical"),
    ("tell me about hospitals", True, "medical"),
    ("I am 45 years old male", True, "medical"),
    ("how does heart work", True, "medical"),
]

all_pass = True
for query, expected_rag, reason in test_cases:
    result = router.decide(query)
    passed = result["call_rag"] == expected_rag
    status = "PASS" if passed else "FAIL"
    if not passed:
        all_pass = False
    print(f"{status} '{query[:25]}...' -> call_rag={result['call_rag']} ({result['reason']})")

print(f"\nRouter tests: {'PASSED' if all_pass else 'FAILED'}")

# Test direct answer
print("\n=== Testing Direct Answer ===")
answer = router.answer_direct("what is fever")
print(f"Answer: {answer[:150]}...")

# Test greeting
print(f"\nGreeting: {router.get_greeting()}")

print("\n=== Testing Memory Agent ===")
from src.diagnostic_rag.agents.memory_agent import MemoryAgent

memory = MemoryAgent()

# Test memory decision
history = [
    {"role": "user", "content": "I have a headache"},
    {"role": "assistant", "content": "Can you tell me more about the headache?"},
]

profile = {"age": None, "sex": None, "symptoms": []}
result = memory.decide_updates("I am 45 years old male", history, profile)
print(f"Memory decision: {result}")

print("\n=== All E2E Tests Complete ===")