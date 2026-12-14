"""run_check: the parts that need no Docker (workflow -> plan, script, markers)."""
from evaluation.run_check import build_script, image_for, limits_for, plan, read_markers

UV = """
name: CI
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: ["3.10", "3.12"]
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: ${{ matrix.python-version }}
      - uses: astral-sh/setup-uv@v7
      - uses: actions/cache@v4
      - run: uv sync
      - run: uv run pytest
  docker:
    runs-on: ubuntu-latest
    steps:
      - run: docker build -t app .
"""


def test_plan_picks_test_job_first_matrix_value_and_replaces_tool_actions():
    p = plan(UV)
    assert p["problem"] is None
    assert p["image"] == "python:3.10"          # 3.10 kept as a string, not 3.1
    assert [(s["kind"], s["script"]) for s in p["steps"]] == [
        ("install", "pip install uv"), ("install", "uv sync"), ("test", "uv run pytest")]
    assert any("actions/cache" in n for n in p["notes"])
    assert any("'docker' not run" in n for n in p["notes"])


def test_plan_reports_workflows_that_cannot_run():
    assert plan("jobs: [").get("problem").startswith("unparseable")
    no_test = "on: push\njobs:\n  a:\n    runs-on: ubuntu-latest\n    steps:\n      - run: pip install .\n"
    assert plan(no_test)["problem"].startswith("no_test_step")


def test_default_python_and_image_mapping():
    wf = "on: push\njobs:\n  t:\n    runs-on: ubuntu-latest\n    steps:\n      - run: python -m pytest\n"
    assert plan(wf)["image"] == "python:3.12"
    assert image_for("3.11.4") == "python:3.11.4"
    assert image_for("3.x") == "python:3"
    assert image_for("pypy3.10") is None


def test_script_quotes_commands_and_markers_name_the_failing_step():
    steps = plan(UV)["steps"]
    script = build_script("https://github.com/o/r", "abc123", steps)
    assert "git fetch -q --depth 1 https://github.com/o/r abc123" in script
    assert "bash -e -c 'uv run pytest'" in script

    ok = "##runok clone exit 0\n##runok step 0 exit 0\n##runok step 1 exit 0\n##runok step 2 exit 0\n##runok done\n"
    assert read_markers(ok, steps) == (True, None)
    bad = "##runok clone exit 0\n##runok step 0 exit 0\n##runok step 1 exit 2\n"
    assert read_markers(bad, steps) == (False, "install_failed: step 'Run uv sync' exited 2")
    tests = "##runok clone exit 0\n##runok step 0 exit 0\n##runok step 1 exit 0\n##runok step 2 exit 1\n"
    assert read_markers(tests, steps)[1].startswith("test_failed")
    assert read_markers("##runok clone exit 128\n", steps) == (False, "clone_failed")
    assert read_markers("##runok clone exit 0\n", steps) == (None, None)   # killed: timeout/infra


def test_real_ci_features_matrix_include_dotted_names_and_runner_os():
    wf = """
on: push
jobs:
  unit:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        include:
          - test: {name: unit, command: "pytest -q"}
            py: "3.11"
    steps:
      - uses: actions/setup-python@v7
        with: {python-version: "${{ matrix.py }}"}
      - run: echo ${{ runner.os }} ${{ secrets.TOKEN }}
      - run: uv run ${{ matrix.test.command }}
"""
    p = plan(wf)
    assert p["image"] == "python:3.11"
    assert [s["script"] for s in p["steps"]] == ["echo Linux ", "uv run pytest -q"]
    assert p["steps"][1]["kind"] == "test"
    assert any("secrets.TOKEN" in n for n in p["notes"])


def test_calibrated_rate_counts_only_repos_the_container_can_judge(tmp_path, monkeypatch):
    import evaluation.calibrate as calibrate
    from evaluation.summarize import summarize
    dataset = tmp_path / "repos.json"
    dataset.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(calibrate, "load", lambda split, ds: {
        "a/ok": {"reference_ok": True}, "b/ok": {"reference_ok": True},
        "c/sandbox": {"reference_ok": False, "reason": "test_failed: systemctl"}})
    base = {"split": "dev", "lint_ok": True, "retries": 0, "seconds": 1, "error": None,
            "prompt_version": "x", "model": "m", "lint_errors": [], "run_seconds": 1}
    rows = [{**base, "repo": "a/ok", "run_ok": True}, {**base, "repo": "b/ok", "run_ok": False},
            {**base, "repo": "c/sandbox", "run_ok": False}]
    results = tmp_path / "r.jsonl"
    results.write_text("".join(__import__("json").dumps(r) + "\n" for r in rows), encoding="utf-8")
    s = summarize(results, dataset)
    assert s["run_pass_rate"] == 0.333                 # strict: 1 of 3
    assert s["run_pass_rate_calibrated"] == 0.5        # judged: a and b only
    assert s["not_judgeable"] == {"c/sandbox": "test_failed: systemctl"}


def test_matrix_combinations_follow_github_rules():
    from evaluation.run_check import combinations
    m = {"py": ["3.11", "3.12"], "os": ["ubuntu"], "exclude": [{"py": "3.11"}],
         "include": [{"py": "3.12", "extra": "x"}, {"py": "3.13", "os": "ubuntu"}]}
    assert combinations(m) == [{"py": "3.12", "os": "ubuntu", "extra": "x"}, {"py": "3.13", "os": "ubuntu"}]
    assert combinations(None) == [{}]


def test_step_conditions():
    from evaluation.run_check import condition
    combo = {"check": "Tests", "py": "3.12"}
    assert condition("matrix.check == 'Tests'", combo) is True
    assert condition("${{ matrix.check == 'lint' }}", combo) is False         # case-insensitive
    assert condition("runner.os == 'Linux' && !(matrix.py == '3.9')", combo) is True
    assert condition("failure()", combo) is False
    assert condition("always() || matrix.check == 'x'", combo) is True
    assert condition("contains(github.ref, 'tags')", combo) is None          # cannot tell -> None


def test_plan_picks_the_combination_where_tests_run_and_skips_other_steps():
    wf = """
on: push
jobs:
  checks:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        check: [Lint, Tests]
    steps:
      - run: ruff check .
        if: matrix.check == 'Lint'
      - run: echo "$GITHUB_WORKSPACE/.venv/bin" >> "$GITHUB_PATH"
        if: matrix.check == 'Tests'
      - run: pytest
        if: matrix.check == 'Tests'
"""
    p = plan(wf)
    assert [s["script"] for s in p["steps"]] == ['echo "$GITHUB_WORKSPACE/.venv/bin" >> "$GITHUB_PATH"', "pytest"]
    script = build_script("u", "c", p["steps"])
    assert "GITHUB_PATH=/tmp/gh/path" in script and "( load_gh;" in script


def test_docker_limits_follow_the_machine():
    gib = 1024 ** 3
    # PC with 16 CPUs / 8 GB: the targets (4 CPUs, 6 GiB) fit
    assert limits_for(16, 8 * gib) == ["--cpus", "4", "--memory", "6144m"]
    # a smaller machine (2 CPUs, ~7 GB): capped, 25% memory left to the host
    assert limits_for(2, 7 * gib) == ["--cpus", "2", "--memory", f"{int(7 * gib * 0.75) // 1024 ** 2}m"]
