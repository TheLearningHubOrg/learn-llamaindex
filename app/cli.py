"""Ask the starter index a question from the terminal.

Example: python -m app.cli "How many sick days do I get?" --category handbook
"""

from __future__ import annotations

import argparse

from app.service import RagService


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Query the starter index.")
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--category", default=None)
    args = parser.parse_args(argv)

    rag = RagService.from_directory()
    result = rag.ask(args.question, top_k=args.top_k, category=args.category)
    for src in result.sources:
        print(f"{src.score:.3f}  {src.category}/{src.file_name}  {src.text[:70]!r}")
    print()
    print(result.answer)


if __name__ == "__main__":
    main()
