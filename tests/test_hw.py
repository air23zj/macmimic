"""Linux CPU detection (hw._linux_cpu) on made-up /sys trees."""

from supermimic_mlx.hw import _cpu_list, _linux_cpu


def _tree(tmp_path, siblings: list[str], atom: str | None = None):
    for c, sib in enumerate(siblings):
        d = tmp_path / "system" / "cpu" / f"cpu{c}" / "topology"
        d.mkdir(parents=True)
        (d / "thread_siblings_list").write_text(sib + "\n")
    if atom is not None:
        (tmp_path / "cpu_atom").mkdir()
        (tmp_path / "cpu_atom" / "cpus").write_text(atom + "\n")
    (tmp_path / "cpuinfo").write_text("processor\t: 0\nmodel name\t: Some CPU\n")
    return str(tmp_path), str(tmp_path / "cpuinfo")


def test_cpu_list():
    assert _cpu_list("0-3,8,10-11\n") == {0, 1, 2, 3, 8, 10, 11}
    assert _cpu_list("") == set()


def test_hybrid(tmp_path):  # 2 performance cores with hyperthreads, 4 efficiency cores
    sysfs, info = _tree(tmp_path, ["0-1", "0-1", "2-3", "2-3", "4", "5", "6", "7"], atom="4-7")
    assert _linux_cpu(sysfs, info, set(range(8))) == ("Some CPU", 2, 4)
    assert _linux_cpu(sysfs, info, {0, 1, 4}) == ("Some CPU", 1, 1)  # restricted by taskset / a container


def test_uniform(tmp_path):
    sysfs, info = _tree(tmp_path, ["0,2", "1,3", "0,2", "1,3"])
    assert _linux_cpu(sysfs, info, set(range(4))) == ("Some CPU", 2, 0)
