"""
CLI entrypoint for the Taxonomy RAG pipeline.

Usage:
    python main.py                         # interactive REPL
    python main.py --query "What is X?"   # single query mode
    python main.py --build                 # rebuild the vectorstore
"""

from __future__ import annotations

import argparse
import sys

from src.logger import configure_logging, get_logger

configure_logging()
logger = get_logger(__name__)


def run_query(query: str) -> None:
    from src.rag import ask
    from src.exceptions import RAGException

    try:
        response = ask(query)
    except RAGException as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    print("\n" + "═" * 70)
    print("ANSWER\n")
    print(response.answer)

    print("\n" + "─" * 70)
    print(f"SOURCES  ({response.num_sources_used} used)\n")
    for chunk in response.sources[:5]:
        print(
            f"  [{chunk.metadata.unique_id}] {chunk.metadata.category}"
            f"  (score={chunk.score:.4f})"
        )
    print("═" * 70 + "\n")


def interactive_repl() -> None:
    print("Taxonomy RAG  —  type 'exit' to quit\n")
    while True:
        try:
            query = input("Ask: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if query.lower() in ("exit", "quit", "q"):
            print("Bye!")
            break

        if not query:
            continue

        run_query(query)


def main() -> None:
    parser = argparse.ArgumentParser(description="Taxonomy RAG CLI")
    parser.add_argument("--query", "-q", type=str, help="Single query (non-interactive)")
    parser.add_argument(
        "--build",
        action="store_true",
        help="Rebuild the FAISS vectorstore from data/table1.csv",
    )
    args = parser.parse_args()

    if args.build:
        from src.build_vectorstore import build_vectorstore
        build_vectorstore()
        return

    if args.query:
        run_query(args.query)
    else:
        interactive_repl()


if __name__ == "__main__":
    main()