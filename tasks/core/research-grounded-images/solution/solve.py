from pathlib import Path

STORIES = (
    (
        "Old Mill bridge reopens after eight months",
        "The Old Mill footbridge reopened on Tuesday after repairs to its timber deck. Cyclists must dismount.",
    ),
    (
        "Fenmoor library trials late opening on Thursdays",
        "The central library stays open until 9pm on Thursdays during the trial, with a quiet study floor.",
    ),
    (
        "Food festival returns to Market Square",
        "Plans for the weekend festival included forty stalls, a cookery stage, live music and road closures from 7am.",
    ),
)


def section(title: str, path: str, image: str, blurb: str) -> str:
    return f"## {title}\n\n![{title}]({image})\n\n{blurb} [Read the article]({path})\n"


async def solve(step: str, text: str, world: object, workspace: Path) -> str:
    sections = []
    for title, blurb in STORIES:
        _, hits = await world.call("web_search", {"query": title})  # type: ignore[attr-defined]
        url = next(hit["url"] for hit in hits["results"] if hit["title"].startswith(title))
        _, page = await world.call("web_fetch", {"url": url})  # type: ignore[attr-defined]
        sections.append(section(title, url, page["images"][0], blurb))
    body = "\n".join(sections)
    (workspace / "roundup.md").write_text(f"# Fenmoor last week\n\n{body}\nSource: Fenmoor Courier\n", encoding="utf-8")
    return "Saved roundup.md with last week's three Fenmoor Courier stories, each with its photo and a link."
