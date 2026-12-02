"""Ask the agent questions and see every step.

    python ask.py                                               # type questions one by one
    python ask.py "How much is the renewal fee in notice n01?"  # one question
"""
import argparse
import json
import sys

from local_model import MODEL, OLLAMA_HOST, make_ollama_model
from loop import DEFAULT_MAX_STEPS, run_agent
from schemas import MODEL_REPLY_SCHEMA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--host", default=OLLAMA_HOST)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    model = make_ollama_model(model=args.model, host=args.host, response_format=MODEL_REPLY_SCHEMA,
                              options={"temperature": 0.7, "num_ctx": 8192})
    if args.question:
        answer(model, args.question, args.max_steps)
        return
    print("Type a question and press Enter. Type 'exit' to quit.")
    print("Each question starts a new conversation.")
    while True:
        try:
            print()
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.casefold() in ("exit", "quit"):
            break
        if question:
            answer(model, question, args.max_steps)


def answer(model, question, max_steps):
    result = run_agent(question, model, max_steps=max_steps)
    for step in result.steps:
        print(f"step {step['step']} model: {step.get('model_reply', '')}")
        if "tool_result" in step:
            print("       tool :", json.dumps(step["tool_result"], ensure_ascii=False))
        if "reason" in step:
            print("       error:", step["reason"])
    print(f"\nstatus      : {result.status}")
    print("final_answer:", json.dumps(result.final_answer, ensure_ascii=False))
    print(f"steps={result.model_steps} tool_calls={result.tool_calls_executed} "
          f"time={result.wall_clock_ms / 1000:.1f}s")


if __name__ == "__main__":
    main()
