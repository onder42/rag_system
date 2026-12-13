from main import build_app


def run_interactive_memory_test():
    services = build_app()
    chat_service = services["chat"]

    session_id = input("Enter session ID (default 'test_memory_session'): ").strip()
    if not session_id:
        session_id = "test_memory_session"

    print(f"\n--- Interactive Memory & Chat Test (Session: {session_id}) ---")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Exiting.")
            break

        result = chat_service.send_message(user_input, thread_id=session_id)
        retrieved = result.get("retrieved_context", "")
        ai_reply = result["response"].content

        print("\n[Retrieved Memory Context]")
        print(retrieved if retrieved else "(None - no past memories matched above threshold)")
        print("\n[AI Response]")
        print(ai_reply)
        print("-" * 60 + "\n")


if __name__ == "__main__":
    run_interactive_memory_test()