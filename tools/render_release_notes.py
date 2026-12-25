"""Render one changelog section to stdout; publication is a separate action."""
import argparse
from pathlib import Path
import re


def _section_index(lines: list[str], version: str) -> int:
    exact = "## " + version
    if exact in lines:
        return lines.index(exact)
    escaped = re.escape(version)
    pattern = re.compile(rf"^##\s+(?:\[{escaped}\](?:\s|$)|{escaped}\s+\S)")
    matches = [i for i, line in enumerate(lines) if pattern.match(line)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous changelog sections for {version!r}")
    raise ValueError(f"No exact changelog section {version!r}")


def render(changelog, version):
    lines = Path(changelog).read_text(encoding="utf-8").splitlines()
    start = _section_index(lines, version) + 1
    stop = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
    body = "\n".join(lines[start:stop]).strip()
    if not body:
        raise ValueError("Release notes cannot be empty")
    return "# " + version + "\n\n" + body + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--changelog", type=Path, default=Path(__file__).resolve().parents[1] / "CHANGELOG.md")
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    print(render(args.changelog, args.version), end="")


if __name__ == "__main__":
    main()
