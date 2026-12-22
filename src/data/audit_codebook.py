
from html.parser import HTMLParser
from pathlib import Path
import json
import re


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CODEBOOK_PATH = (
    PROJECT_ROOT
    / "docs"
    / "reference"
    / "codebook23_llcp-v2-508"
    / "USCODE23_LLCP_021924.HTML"
)

REPORT_DIR = PROJECT_ROOT / "reports"
JSON_REPORT = REPORT_DIR / "codebook_audit.json"
MARKDOWN_REPORT = REPORT_DIR / "codebook_audit.md"

FEATURES = [
    "GENHLTH",
    "PHYSHLTH",
    "MENTHLTH",
    "SEXVAR",
    "_AGE80",
    "EDUCA",
    "INCOME3",
    "BPHIGH6",
    "TOLDHI3",
    "CVDINFR4",
    "CVDCRHD4",
    "CVDSTRK3",
    "ASTHMA3",
    "CHCKDNY2",
    "HAVARTH4",
    "EXERANY2",
    "SMOKE100",
    "ALCDAY4",
    "_BMI5",
]


class CodebookHTMLParser(HTMLParser):
    """Extract individual HTML tables and their cell contents."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables = []
        self.table_stack = []

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()

        if tag == "table":
            self.table_stack.append({"rows": [], "row": None, "cell": None})

        elif tag == "tr" and self.table_stack:
            self.table_stack[-1]["row"] = []

        elif tag in ("td", "th") and self.table_stack:
            self.table_stack[-1]["cell"] = []

        elif tag == "br" and self.table_stack:
            cell = self.table_stack[-1]["cell"]
            if cell is not None:
                cell.append(" ")

    def handle_data(self, data):
        if self.table_stack:
            cell = self.table_stack[-1]["cell"]
            if cell is not None:
                cell.append(data)

    def handle_endtag(self, tag):
        tag = tag.lower()

        if not self.table_stack:
            return

        current = self.table_stack[-1]

        if tag in ("td", "th"):
            if current["cell"] is not None:
                cell_text = normalize("".join(current["cell"]))

                if current["row"] is not None:
                    current["row"].append(cell_text)

                current["cell"] = None

        elif tag == "tr":
            if current["row"] is not None:
                current["rows"].append(current["row"])
                current["row"] = None

        elif tag == "table":
            completed = self.table_stack.pop()
            self.tables.append(completed["rows"])


def normalize(value):
    """Normalize whitespace and HTML text."""
    return re.sub(r"\s+", " ", value).strip()


def extract_metadata(rows, feature):
    """Extract variable metadata from the table's descriptive row."""

    combined = " ".join(
        cell
        for row in rows
        for cell in row
    )

    patterns = {
        "label": r"Label:\s*(.*?)\s*Section Name:",
        "section": r"Section Name:\s*(.*?)\s*(?:Core Section Number|Section Number|Module Number):",
        "variable_type": r"Type of Variable:\s*(.*?)\s*SAS Variable Name:",
        "question": r"Question:\s*(.*?)(?=$)",
    }

    metadata = {}

    for field, pattern in patterns.items():
        match = re.search(pattern, combined, flags=re.IGNORECASE)

        metadata[field] = (
            normalize(match.group(1))
            if match
            else None
        )

    metadata["feature"] = feature

    return metadata


def extract_feature_table(tables, feature):
    """Find the table containing the requested SAS variable."""

    marker = re.compile(
        rf"SAS Variable Name:\s*{re.escape(feature)}\b",
        flags=re.IGNORECASE,
    )

    for rows in tables:
        combined = " ".join(
            cell
            for row in rows
            for cell in row
        )

        if not marker.search(combined):
            continue

        metadata = extract_metadata(rows, feature)

        response_rows = []

        for row in rows:
            if len(row) < 2:
                continue

            first = normalize(row[0])
            second = normalize(row[1])

            if first.lower() == "value":
                continue

            if second.lower() == "value label":
                continue

            if first and second:
                response_rows.append({
                    "value": first,
                    "value_label": second,
                    "frequency": row[2] if len(row) > 2 else None,
                    "percentage": row[3] if len(row) > 3 else None,
                    "weighted_percentage": row[4] if len(row) > 4 else None,
                })

        metadata["response_values"] = response_rows

        return metadata

    return None


def write_markdown(results):
    """Generate a readable Markdown audit report."""

    lines = [
        "# CDC BRFSS 2023 Codebook Audit",
        "",
        "Automatically extracted codebook evidence.",
        "",
        "**Important:** Extraction does not equal preprocessing approval.",
        "",
    ]

    found = sum(
        result["status"] == "FOUND"
        for result in results
    )

    lines.extend([
        f"- Features requested: {len(FEATURES)}",
        f"- Features found: {found}",
        f"- Features not found: {len(FEATURES) - found}",
        "",
        "---",
        "",
    ])

    for result in results:
        feature = result["feature"]

        lines.extend([
            f"## {feature}",
            "",
            f"**Extraction status:** {result['status']}",
            "",
        ])

        if result["status"] != "FOUND":
            lines.extend([
                "Codebook section was not located automatically.",
                "",
            ])
            continue

        metadata = result["metadata"]

        lines.extend([
            f"- **Label:** {metadata.get('label')}",
            f"- **Section:** {metadata.get('section')}",
            f"- **Variable type:** {metadata.get('variable_type')}",
            f"- **Question:** {metadata.get('question')}",
            "",
            "| Value | Value label | Frequency | Percentage | Weighted percentage |",
            "|---|---|---:|---:|---:|",
        ])

        for item in metadata["response_values"]:
            values = [
                item.get("value") or "",
                item.get("value_label") or "",
                item.get("frequency") or "",
                item.get("percentage") or "",
                item.get("weighted_percentage") or "",
            ]

            values = [
                str(value).replace("|", "\\|")
                for value in values
            ]

            lines.append("| " + " | ".join(values) + " |")

        lines.append("")

    MARKDOWN_REPORT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main():
    if not CODEBOOK_PATH.exists():
        raise FileNotFoundError(
            f"Codebook not found: {CODEBOOK_PATH}"
        )

    print("Reading CDC BRFSS 2023 codebook...")

    html = CODEBOOK_PATH.read_text(
        encoding="utf-8",
        errors="replace",
    )

    parser = CodebookHTMLParser()
    parser.feed(html)

    print(f"HTML tables extracted: {len(parser.tables)}")
    print(f"Auditing {len(FEATURES)} selected features...")
    print()

    results = []

    for feature in FEATURES:
        extracted = extract_feature_table(
            parser.tables,
            feature,
        )

        if extracted is None:
            results.append({
                "feature": feature,
                "status": "NOT_FOUND",
                "metadata": None,
            })

            print(f"[NOT FOUND] {feature}")

        else:
            results.append({
                "feature": feature,
                "status": "FOUND",
                "metadata": extracted,
            })

            print(
                f"[FOUND] {feature}: "
                f"{len(extracted['response_values'])} response rows"
            )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    JSON_REPORT.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    write_markdown(results)

    found = sum(
        result["status"] == "FOUND"
        for result in results
    )

    print()
    print("=" * 55)
    print("CODEBOOK AUDIT SUMMARY")
    print("=" * 55)
    print(f"Total features : {len(FEATURES)}")
    print(f"Found          : {found}")
    print(f"Not found      : {len(FEATURES) - found}")
    print()
    print(f"JSON report    : {JSON_REPORT}")
    print(f"Markdown report: {MARKDOWN_REPORT}")


if __name__ == "__main__":
    main()

