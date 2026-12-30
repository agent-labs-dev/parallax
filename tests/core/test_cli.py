"""The command line, run for real on agents with no model and a scripted judge. No Docker, no network."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from inspect_ai.log import read_eval_log
from inspect_ai.model import ModelCost, ModelInfo, ModelOutput, get_model, set_model_info
from parallax import agents, cli, plan
from parallax.agents import Product, controls

TASKS = Path(__file__).parent / "fixtures" / "tasks"
BUDGET = ["--budget", "10", "--reserve", "1"]


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    async def reply(input, tools, tool_choice, config):
        asked = json.loads(input[1].text)
        idle = controls.CLAIM in json.dumps(asked["evidence"])
        items = [{"q": q, "why": "scripted", "yes": q == "valid_execution" or not idle} for q in asked["questions"]]
        return ModelOutput.from_content("scripted", json.dumps({"items": items}))

    cost = ModelCost(input=10, output=0, input_cache_write=0, input_cache_read=0)  # so a judged trial costs something
    set_model_info("mockllm/scripted", ModelInfo(cost=cost))
    judge = get_model("mockllm/scripted", custom_outputs=reply, memoize=False)
    monkeypatch.setattr(plan, "judges", lambda models: [judge])
    products = {
        "oracle": Product(controls.oracle),
        "null-claim": Product(controls.null("null-claim", controls.CLAIM)),
    }
    monkeypatch.setattr(agents, "load", products.__getitem__)


def run(out: Path, *extra: str) -> int:
    return cli.main(["run", "--tasks", str(TASKS), "mini-mail", *BUDGET, "--out", str(out), *extra])


def test_a_run_is_shown_compared_and_never_paid_for_twice(offline, tmp_path, capsys):
    out = tmp_path / "one"
    assert run(out, "--harness", "oracle,null-claim") == cli.OK
    first = capsys.readouterr().out
    assert "| oracle | none/none | 1 | 0 | 0 |" in first and "| null-claim | none/none | 0 | 1 | 0 |" in first
    # Inspect hashes this setting even for a control with no model. Keep existing logs resumable.
    saved = read_eval_log(next(out.glob("*.eval")), header_only=True).eval
    assert saved.model_generate_config.max_tokens == cli.MAX_TOKENS
    spent = (out / "budget.jsonl").read_text()
    settled = [row for row in map(json.loads, spent.splitlines()) if row["event"] == "settle"]
    assert len(settled) == 2 and all(0 < row["charge_usd"] < 1 for row in settled)

    assert run(out, "--harness", "oracle,null-claim") == cli.OK
    assert '"reserve"' not in (out / "budget.jsonl").read_text().removeprefix(spent)
    capsys.readouterr()

    assert cli.main(["show", str(out)]) == cli.OK
    assert "null-claim, mini-mail #1: fail" in capsys.readouterr().out
    assert cli.main(["compare", f"{out}:oracle", f"{out}:null-claim"]) == cli.OK
    assert "one:oracle minus one:null-claim: +100.0 points" in capsys.readouterr().out


def test_two_runs_of_one_harness_are_compared_by_directory(offline, tmp_path, capsys):
    for name in ("before", "after"):
        assert run(tmp_path / name, "--harness", "oracle") == cli.OK
    assert cli.main(["compare", str(tmp_path / "after"), str(tmp_path / "before")]) == cli.OK
    assert "after:oracle minus before:oracle: +0.0 points" in capsys.readouterr().out


def test_a_dry_run_names_what_is_left_out_and_writes_nothing(offline, tmp_path, capsys):
    argv = ["run", "--tasks", str(TASKS), *BUDGET, "--harness", "oracle", "--dry-run", "--out", str(tmp_path / "no")]
    assert cli.main(argv) == cli.OK
    said = capsys.readouterr().out
    assert "left out: " in said and "mini-mail" in said
    assert not (tmp_path / "no").exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "no-such-task", "--harness", "oracle", *BUDGET],
        ["run", "conformance", "--harness", "oracle,oracle", *BUDGET],
        ["run", "conformance", "--harness", "no-such-harness", *BUDGET, "--dry-run"],
        ["compare", "nowhere", "nowhere"],
        ["show", "nowhere"],
    ],
)
def test_bad_invocations_are_usage_errors(argv: list[str]) -> None:
    assert cli.main(argv) == cli.USAGE


def test_a_harness_that_requires_an_explicit_model_still_needs_one(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(agents, "load", lambda name: Product(controls.oracle, needs_model=True))
    assert run(tmp_path, "--harness", "custom") == cli.USAGE
    assert "--model" in capsys.readouterr().err


def test_an_unsupported_default_names_the_product(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(agents, "load", lambda name: Product(controls.oracle, default_model="vendor/model"))
    assert run(tmp_path, "--harness", "custom") == cli.USAGE
    assert "custom default" in capsys.readouterr().err


def test_a_dry_run_can_list_tasks_before_the_model_is_chosen(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(agents, "load", lambda name: Product(controls.oracle, needs_model=True))
    assert run(tmp_path, "--harness", "custom", "--dry-run") == cli.OK
    assert "mini-mail" in capsys.readouterr().out


def test_each_product_is_priced_and_resumed_on_its_own_model(offline, monkeypatch, tmp_path, capsys):
    hermes = agents.builtin("hermes")
    assert hermes.version == 1
    default = hermes.default_model
    assert default == "openrouter/z-ai/glm-5.3"
    products = {
        "hermes": Product(controls.oracle, default_model=default, version=hermes.version),
        "other": Product(controls.null("other", controls.CLAIM)),
    }
    monkeypatch.setattr(agents, "load", products.__getitem__)
    priced = []
    monkeypatch.setattr(plan, "price", lambda model, client: priced.append(model))
    monkeypatch.setattr(
        plan, "agent", lambda name, config: get_model(name.replace("openrouter/", "mockllm/"), config=config)
    )

    args = ["--harness", "hermes,other"]
    assert run(tmp_path, *args) == cli.OK
    assert default in priced
    first = capsys.readouterr().out
    assert "| hermes | mockllm/z-ai/glm-5.3 |" in first and "| other | none/none |" in first
    assert run(tmp_path, *args) == cli.OK
    override = "openrouter/vendor/override"
    assert run(tmp_path, *args, "--model", override) == cli.USAGE
    assert "other settings: the model" in capsys.readouterr().err
    priced.clear()
    assert run(tmp_path / "another", *args, "--model", override) == cli.OK
    assert override in priced and default not in priced
    assert capsys.readouterr().out.count("| mockllm/vendor/override |") == 2


def test_a_missing_key_is_an_environment_error(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    argv = ["run", "--tasks", str(TASKS), "mini-mail", "--harness", "oracle", *BUDGET, "--out", str(tmp_path)]
    assert cli.main(argv) == cli.ENVIRONMENT
    assert "OPENROUTER_API_KEY" in capsys.readouterr().err


def test_a_run_that_could_not_start_is_an_environment_error(offline, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("DOCKER_HOST", f"unix://{tmp_path}/none.sock")
    monkeypatch.setattr(agents, "load", lambda name: Product(controls.oracle, controls.COMPOSE))
    assert run(tmp_path / "out", "--harness", "oracle") == cli.ENVIRONMENT
    assert "no trial started" in capsys.readouterr().err


def test_a_resume_with_another_deadline_is_refused_by_name(offline, tmp_path, capsys):
    assert run(tmp_path / "out", "--harness", "oracle") == cli.OK
    assert run(tmp_path / "out", "--harness", "oracle", "--deadline", "60") == cli.USAGE
    assert "other settings: --deadline" in capsys.readouterr().err


def test_a_model_whose_retries_the_budget_cannot_see_is_refused(offline, tmp_path, capsys):
    assert run(tmp_path, "--harness", "oracle", "--model", "openai/gpt-5") == cli.USAGE
    assert "OpenRouter" in capsys.readouterr().err
