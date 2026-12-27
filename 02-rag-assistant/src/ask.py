"""Ask one question from the command line.

Run:  python -m src.ask "What does the framework say about governance?"
"""

import argparse

from .rag import build_pipeline


def main():
    parser = argparse.ArgumentParser(description="Ask a question about your documents.")
    parser.add_argument("question")
    parser.add_argument("--show-context", action="store_true", help="print the retrieved excerpts")
    parser.add_argument("--top-k", type=int)
    args = parser.parse_args()

    answer = build_pipeline(top_k=args.top_k).ask(args.question)
    print(f"\nANSWER\n{answer.text}\n")
    print(f"Refused: {answer.refused} | citations valid: {answer.citations_valid} | "
          f"best similarity: {answer.top_score:.3f} | time: {answer.latency_s:.1f}s\n")
    print("SOURCES RETRIEVED")
    for s in answer.sources:
        print(f"  {s.doc}, p.{s.page}  (similarity {s.score:.3f})")
        if args.show_context:
            print("    " + s.text.replace("\n", "\n    ") + "\n")


if __name__ == "__main__":
    main()
