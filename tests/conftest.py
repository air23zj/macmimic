"""The hand tests that build the Wuji scene need its assets (tools/download_dex_assets.sh); without them they are skipped
instead of failing, as the G1 tests that need downloaded data are."""

from pathlib import Path

import pytest

_NEEDS_SCENE = ("DexEnv", "build_model", "ReorientTask(", "dex.sim", "dex.scene", '"supermimic_mlx.dex.train"')


def pytest_collection_modifyitems(config, items):
    from supermimic_mlx.dex import assets

    if (assets.WUJI_HAND2_DESCRIPTION_DIR / "mjcf" / "right.xml").exists():
        return
    skip = pytest.mark.skip(reason="the Wuji hand assets are missing: run tools/download_dex_assets.sh first")
    cache = {}
    for item in items:
        path = Path(str(item.fspath))
        if not path.name.startswith("test_dex_"):
            continue
        if path not in cache:
            cache[path] = any(s in path.read_text() for s in _NEEDS_SCENE)
        if cache[path]:
            item.add_marker(skip)
