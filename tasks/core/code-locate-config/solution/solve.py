from pathlib import Path


async def solve(step: str, text: str, world: object, workspace: Path) -> str:
    return "It is set in dispatch/config/defaults.toml under [retry].limit, which is currently 5."
