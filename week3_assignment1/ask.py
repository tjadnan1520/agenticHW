"""Ask the agent questions and see every step.

    python ask.py                                               # type questions one by one
    python ask.py "How much is the renewal fee in notice n01?"  # one question
"""
import argparse
import json
import sys

from llm import OllamaModel
from loop import DEFAULT_MAX_STEPS, run_agent
from tools import build_tools


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--host", default="http://localhost:11434")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    model = OllamaModel(args.model, args.host, temperature=0.3, num_ctx=8192, num_predict=256)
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
    record = run_agent(model, build_tools(), "manual", question, max_steps=max_steps)
    for step in record["trace"]:
        print(f"step {step['step']} model: {step['reply']}")
        if "observation" in step:
            print("       tool :", json.dumps(step["observation"], ensure_ascii=False))
    print(f"\nstatus      : {record['status']}")
    print(f"final_answer: {record['final_answer']}")
    if record["error"]:
        print(f"error       : {record['error']}")
    print(f"steps={record['steps']} tool_calls={record['tool_calls']} "
          f"time={record['wall_clock_ms'] / 1000:.1f}s")


if __name__ == "__main__":
    main()
