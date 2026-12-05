from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agent import JobAgent  # noqa: E402
from src.memory import MemoryStore  # noqa: E402
from src.retriever import Retriever  # noqa: E402


def main():
    retriever = Retriever()
    memory = MemoryStore()
    agent = JobAgent(retriever, memory)

    session_id = "cli_demo"
    print("Explainable Job-Matching Agent (CLI demo)")
    print("Type your preferences and job queries. Type 'exit' to quit.\n")
    print(f"Loaded {len(retriever.jobs)} jobs.\n")

    while True:
        try:
            user_message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not user_message:
            continue
        if user_message.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        try:
            response = agent.chat(session_id, user_message)
        except Exception as e:
            print(f"Agent error: {e}\n")
            continue

        print(f"\nAgent: {response.assistant_message}\n")
        print(f"Profile: {response.updated_profile_summary}")
        if response.follow_up_question:
            print(f"Follow-up: {response.follow_up_question}")
        print()


if __name__ == "__main__":
    main()
