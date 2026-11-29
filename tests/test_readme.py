"""The README, the rebuild guide (docs/rebuild.md) and the manual UI checklist (docs/ui-checklist.md) keep up with
the app, the release and the rebuild script. They guard facts, not wording or section order."""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
README = REPO / "README.md"
REBUILD = REPO / "docs" / "rebuild.md"
CHECKLIST = REPO / "docs" / "ui-checklist.md"
RESULTS_SECTION = "How well it works, and its limits"


def _readme() -> str:
    return README.read_text(encoding="utf-8")


def _rebuild() -> str:
    """The rebuild guide, which is part of the record (ADR 0013)."""
    return REBUILD.read_text(encoding="utf-8")


def _checklist() -> str:
    return CHECKLIST.read_text(encoding="utf-8")


def _section(heading: str) -> str:
    """One `## ` section of the README, starting at its heading text."""
    return next(section for section in _readme().split("\n## ")[1:] if section.startswith(heading + "\n"))


# The README: running the app


def test_the_run_section_names_the_fetch_before_the_run_for_podman_and_docker():
    run = _section("Run the app")
    assert "podman compose run --rm fetch" in run
    assert "docker compose run --rm fetch" in run
    assert run.index("compose run --rm fetch") < run.index("podman compose up")
    assert "localhost:8501" in run


def test_the_manual_route_names_the_released_asset_and_its_checksum_file():
    from exportspredictor import release

    run = _section("Run the app")
    asset = release.asset_name(release.RELEASED_VERSION)
    manual = next(line for line in run.splitlines() if "by hand" in line)
    assert asset in manual and asset + release.CHECKSUM_SUFFIX in manual
    assert f"releases/tag/{release.TAG}" in run


def test_the_readme_shows_a_tracked_screenshot_of_the_app():
    image = re.search(r"!\[[^\]]+\]\((docs/images/[^)]+)\)", _readme())
    assert image and (REPO / image.group(1)).is_file()


def test_what_to_try_names_every_app_page():
    tour = _section("What to try")
    missing = [title for title in _page_titles() if title not in tour]
    assert not missing, f"Add these pages to the README's What to try: {missing}"


# The README: the result


def test_the_readme_s_headline_figures_are_the_released_artefact_s():
    import pytest

    from exportspredictor import artefacts, release
    from exportspredictor.paths import artefacts_dir

    folder = artefacts_dir() / release.RELEASED_VERSION
    if not (folder / artefacts.METADATA_FILE).exists():
        pytest.skip(f"The released artefact is not in {artefacts_dir()}")
    report = artefacts.read_evaluation(folder)
    headline = report["headline"]
    section = _section(RESULTS_SECTION)

    assert f"{headline['model']:.3f} against the Naive Baseline's {headline['naive']:.3f}" in section
    assert str(report["test_year"]) in section


def test_the_results_section_says_to_trust_the_order_more_than_the_dollars():
    assert "Trust the order more than the dollars" in _section(RESULTS_SECTION)


# The README: finding your way


def _repo_map() -> str:
    return _readme().split("### Repo map", 1)[1].split("\n## ", 1)[0]


def test_the_repo_map_names_every_top_level_tracked_folder():
    import subprocess

    names = subprocess.run(["git", "ls-files", "-z"], cwd=REPO, capture_output=True, check=True).stdout.decode()
    folders = {name.split("/", 1)[0] for name in names.split("\0") if "/" in name}
    repo_map = _repo_map()
    missing = sorted(folder for folder in folders if f"`{folder}/`" not in repo_map)
    assert not missing, f"Add these folders to the README's repo map: {missing}"


def test_the_reading_order_starts_at_the_notebook_then_the_package_and_links_the_model_history():
    order = _section("Go deeper")
    assert order.index("notebooks/exports_predictor.ipynb") < order.index("src/exportspredictor/")
    assert "(notebooks/model_history.ipynb)" in order


def test_the_readme_gives_the_development_commands_and_links_the_rebuild_guide():
    section = _section("Develop and reproduce")
    assert "uv sync" in section
    assert "scripts/rebuild.py" in section
    assert "(docs/rebuild.md)" in section


def test_the_readme_says_retraining_needs_an_nvidia_gpu_and_is_not_needed_to_run_the_app():
    section = _section("Develop and reproduce")
    assert "NVIDIA GPU" in section
    assert "not needed to run the app" in section


# The rebuild guide


def test_the_rebuild_guide_names_every_step_of_the_rebuild_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("rebuild", REPO / "scripts" / "rebuild.py")
    rebuild = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rebuild)
    guide = _rebuild()

    missing = [step.name for step in rebuild.STEPS if step.name not in guide]
    assert not missing, f"Add these rebuild steps to docs/rebuild.md: {missing}"


def test_the_rebuild_guide_gives_the_pipeline_command():
    assert "python -m exportspredictor.pipeline" in _rebuild()


def test_the_rebuild_guide_says_how_the_containers_pick_up_a_new_version_or_new_code():
    guide = _rebuild()
    assert "read-only" in guide and "podman compose restart api" in guide
    assert "pipeline rereach" in guide and "format-3" in guide
    assert "podman compose up --build" in guide


def test_the_rebuild_guide_sends_history_only_commands_to_the_model_history():
    guide = _rebuild()
    assert "[Reproduce this record](../notebooks/model_history.ipynb)" in guide
    assert "--gain-ladder" not in guide and "pipeline compare" not in guide


def test_the_rebuild_guide_says_the_notebook_reads_saved_results_and_how_long_it_takes():
    row = next(line for line in _rebuild().splitlines() if "notebooks/exports_predictor.ipynb" in line)
    assert "saved results" in row and "minutes" in row
    assert "fits" not in row and "rebuilds" not in row  # it builds no table and fits no benchmark


def test_the_rebuild_guide_names_the_command_that_refreshes_the_notebook_s_outputs():
    assert "uv run python scripts/rebuild.py --only notebook" in _rebuild()


def test_the_rebuild_guide_links_to_the_checklist():
    assert "(ui-checklist.md)" in _rebuild()


# The manual UI checklist


def _page_titles() -> list[str]:
    """The title of every page the router (app/Home.py) declares."""
    router = (REPO / "app" / "Home.py").read_text(encoding="utf-8")
    return re.findall(r'st\.Page\([^)]*title="([^"]+)"', router)


def test_checklist_names_every_app_page():
    checklist = _checklist()
    missing = [title for title in _page_titles() if title not in checklist]
    assert not missing, f"Add these pages to docs/ui-checklist.md: {missing}"


def test_checklist_covers_a_scenario_run_and_a_csv_export():
    checklist = _checklist()
    assert "Scenario" in checklist
    assert "CSV" in checklist


def test_checklist_checks_values_are_in_usd_with_no_pounds():
    checklist = _checklist()
    assert "USD" in checklist
    assert "£" not in checklist


def test_checklist_states_the_app_is_designed_for_1280_px_and_not_for_phones():
    checklist = _checklist()
    assert "1280 px" in checklist
    assert "phones" in checklist.lower()


def test_checklist_mentions_no_removed_page():
    checklist = _checklist()
    removed = ["Why?", "Product to Markets", "Product → Markets", "Market to Products", "Market → Products"]
    named = [title for title in removed if title in checklist]
    assert not named, f"docs/ui-checklist.md still names removed pages: {named}"


def test_checklist_covers_the_market_reach_sentence_in_the_market_view_and_the_panel():
    lines = [line for line in _checklist().splitlines() if "Market Reach" in line]
    assert any("Choose a Market" in line for line in lines)
    assert any("panel" in line for line in lines)


def test_checklist_covers_the_tie_proof_large_market_and_market_reach_figures():
    checklist = _checklist()
    for figure in ("tie-proof", "30 largest", "What Market Reach changes", "by size", "UK pairs"):
        assert figure in checklist, figure
