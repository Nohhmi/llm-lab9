"""Score the selected tests by task."""

import pytest

SELECTED = pytest.StashKey[dict[str, set[str]]]()
TASKS = {
    "test_protocol.py": ("Task 1  Action Parsing", 10),
    "test_context.py": ("Task 2  Context Management", 15),
    "test_agent.py": ("Task 3  Agent Loop", 30),
    "test_memory.py": ("Task 4  Working Memory", 15),
}


def pytest_collection_finish(session):
    selected = {name: set() for name in TASKS}
    for item in session.items:
        if item.path.name in TASKS and item.path.parent.name == "tests":
            selected[item.path.name].add(item.nodeid)
    session.config.stash[SELECTED] = selected


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_terminal_summary(terminalreporter, config):
    yield
    if config.option.collectonly:
        return
    stats = terminalreporter.stats
    passed = {r.nodeid for r in stats.get("passed", []) if not hasattr(r, "wasxfail")}
    passed -= {r.nodeid for r in stats.get("error", [])}
    selected = config.stash.get(SELECTED, {})
    if not any(selected.values()):
        return
    complete = all(len(selected[name]) == total for name, (_, total) in TASKS.items())
    terminalreporter.write_sep("=", "Lab 9 | Public tests | 1 point per case")
    total_score = 0
    for name, (title, maximum) in TASKS.items():
        score = len(selected[name] & passed)
        total_score += score
        if selected[name]:
            terminalreporter.write_line(f"{title:30} {score:2} / {maximum}")
    if complete:
        terminalreporter.write_line(f"{'Total Score':30} {total_score:2} / 70")
    else:
        terminalreporter.write_line("Partial selection. Run 'uv run pytest' for the full score.")
