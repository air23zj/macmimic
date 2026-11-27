"""The hand tests that build the Wuji scene need its assets (tools/download_dex_assets.sh), and those that build the pen
environment also the pen-spin clips; without them they are skipped instead of failing, as the G1 tests that need
downloaded data are."""

from pathlib import Path

import pytest

_NEEDS_SCENE = ("DexEnv", "build_model", "ReorientTask(", "dex.sim", "dex.scene", '"supermimic_mlx.dex.train"')
_NEEDS_PEN = ("PenEnv", "pen.sim")  # not the pen scene alone (its assets are the hand's download)


def pytest_collection_modifyitems(config, items):
    from supermimic_mlx.dex import assets
    from supermimic_mlx.dex.pen.clips import PEN_DIR

    missing = []
    if not (assets.WUJI_HAND2_DESCRIPTION_DIR / "mjcf" / "right.xml").exists():
        missing.append((_NEEDS_SCENE, "the Wuji hand assets are missing"))
    if not (PEN_DIR / "clips" / "03_continuous_multi_axis" / "index.json").exists():
        missing.append((_NEEDS_PEN, "the pen-spin clips are missing"))
    if not missing:
        return
    cache = {}
    for item in items:
        path = Path(str(item.fspath))
        if not path.name.startswith("test_dex_"):
            continue
        if path not in cache:
            text = path.read_text()
            cache[path] = next((why for pats, why in missing if any(s in text for s in pats)), None)
        if cache[path]:
            item.add_marker(pytest.mark.skip(reason=f"{cache[path]}: run tools/download_dex_assets.sh first"))
