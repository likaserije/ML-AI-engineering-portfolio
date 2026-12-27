"""Find which PDF page contains a phrase. Handy when writing your evaluation questions,
because the page number must be the one your PDF viewer shows (not the printed page number).

Run:  python -m src.find "confabulation"
"""

import argparse

from . import config
from .documents import load_documents


def main():
    parser = argparse.ArgumentParser(description="Find which PDF pages contain a phrase.")
    parser.add_argument("phrase")
    parser.add_argument("--docs", default=str(config.DOCS_DIR))
    args = parser.parse_args()

    needle, hits = args.phrase.lower(), 0
    for page in load_documents(args.docs):
        position = page.text.lower().find(needle)
        if position >= 0:
            hits += 1
            snippet = page.text[max(0, position - 80): position + 120].replace("\n", " ")
            print(f"{page.doc}  |  PDF page {page.page}  |  ...{snippet}...")
    if not hits:
        print("No pages contain that phrase (try a shorter or differently spelled phrase).")


if __name__ == "__main__":
    main()
