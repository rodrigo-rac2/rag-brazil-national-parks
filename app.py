"""Command-line app: ask for a Brazilian national park recommendation.

    python app.py "Where can I see whales?"
    python app.py --region North "I want a jungle river trip"
    python app.py            # interactive mode
"""

import argparse

from rag import ParksRAG


def show(rag: ParksRAG, question: str, region: str | None, limit: int) -> None:
    result = rag.ask(question, limit=limit, region=region)
    print("\nRetrieved parks:")
    for park in result["sources"]:
        print(f"  {park['score']:.3f}  {park['name']} ({park['state']})")
    print(f"\nAnswer:\n{result['answer']}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG travel guide for Brazilian national parks")
    parser.add_argument("question", nargs="?", help="Your question. Leave empty for interactive mode.")
    parser.add_argument("--region", choices=["North", "Northeast", "Center-West", "Southeast", "South"])
    parser.add_argument("--limit", type=int, default=3, help="How many parks to retrieve")
    args = parser.parse_args()

    print("Indexing parks in Qdrant...")
    rag = ParksRAG()

    if args.question:
        show(rag, args.question, args.region, args.limit)
        return

    print("Ask about Brazilian national parks (empty line to quit).")
    while question := input("> ").strip():
        show(rag, question, args.region, args.limit)


if __name__ == "__main__":
    main()
