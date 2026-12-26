import re
from pathlib import Path

import pymupdf

DATA_DIR = Path(__file__).parent.parent / "data"

CATEGORIES = {
    "sample_1.pdf": "Fixed Deposits and Wealth",
    "sample_2.pdf": "Payments, UPI and Refunds",
    "sample_3.pdf": "Credit Cards",
    "sample_4.pdf": "Savings Accounts",
    "sample_5.pdf": "Personal Loans",
    "sample_6.pdf": "KYC and Security",
}

HEADING = re.compile(r"^Section \d+(\.\d+)?: ")
FAQ_START = re.compile(r"^Q\d+:")
CASE_TAG = re.compile(r"\((?:[^()]*?)(?:case|query|inquiry)\s*\d+\)", re.I)


def page_lines(page):
    # rebuild rows from word positions so table cells stay on one line
    rows = []
    for x0, y0, x1, y1, word, *_ in sorted(page.get_text("words"), key=lambda w: (w[3], w[0])):
        if rows and abs(rows[-1][0] - y1) < 3:
            rows[-1][1].append((x0, x1, word))
        else:
            rows.append((y1, [(x0, x1, word)]))

    for _, words in rows:
        words.sort()
        line = words[0][2]
        for prev, cur in zip(words, words[1:]):
            line += (" | " if cur[0] - prev[1] > 18 else " ") + cur[2]
        # the rupee symbol extracts as a box or a capital I
        yield re.sub(r"(?<![A-Za-z])[I■](?=\d)", "₹", line).replace("**", "")


def read_sections(path):
    section, lines, start = None, [], 1
    with pymupdf.open(path) as doc:
        for number, page in enumerate(doc, 1):
            for line in page_lines(page):
                if HEADING.match(line) and "](" not in line:
                    if section:
                        yield section, start, lines
                    section, lines, start = line, [], number
                elif section:
                    lines.append((number, line))
    yield section, start, lines


def split_faqs(lines):
    block = []
    for page, line in lines:
        if FAQ_START.match(line) and block:
            yield block
            block = []
        if FAQ_START.match(line) or block:
            block.append((page, line))
    if block:
        yield block


def split_text(lines, size=900):
    chunk, page = "", None
    for number, line in lines:
        if chunk and len(chunk) + len(line) > size:
            yield page, chunk
            chunk = chunk[-120:]
            page = number
        page = page or number
        chunk += "\n" + line
    if chunk:
        yield page, chunk


def load_chunks():
    chunks, seen = [], set()

    def add(source, section, page, text, key):
        if key in seen:
            return
        seen.add(key)
        chunks.append({
            "id": len(chunks),
            "source": source,
            "category": CATEGORIES[source],
            "section": section,
            "page": page,
            "text": f"{CATEGORIES[source]} - {section}\n{text.strip()}",
        })

    for source in CATEGORIES:
        for section, start, lines in read_sections(DATA_DIR / source):
            faqs = list(split_faqs(lines))
            if faqs:
                for block in faqs:
                    text = " ".join(line for _, line in block)
                    text = CASE_TAG.sub("", re.sub(r"^Q\d+:\s*", "", text))
                    # the section numbers quoted inside FAQs are often wrong
                    text = re.sub(r"(According to|Under|As per) [^,]*?Section \d{1,2}(\.\d)?\b[^,]*, ", "", text)
                    text = re.sub(r"\s*[\[(]?Section \d{1,2}(\.\d)?\b[\])]?", "", text)
                    add(source, "FAQ", block[0][0], text, (source, text.split("?")[0].lower()))
                continue

            for page, text in split_text(lines):
                key = text
                # filler sections only differ by their running number
                if re.search(r"Standards \d+$", section):
                    key = re.sub(r"\d+", "", text)
                add(source, section, page, text, (source, key))

    return chunks
