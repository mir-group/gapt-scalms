import pytest

from gapt_scalms.systems import parse_composition, select_frames, trajectory_files


def test_parse_composition():
    assert parse_composition("Ga30Pt70") == (30, 70)
    with pytest.raises(ValueError):
        parse_composition("Pt70Ga30")


def test_trajectory_files_physical_order(tmp_path):
    files = trajectory_files("set2", 303, "Ga50Pt50", segments=("ss", "rampup"),
                             root=tmp_path)
    folder = f"{tmp_path}/set2-303atoms/Ga50Pt50"
    assert files == [
        f"{folder}/Ga50Pt50_303_300-773K_rampup_1.all.bin",
        f"{folder}/Ga50Pt50_303_300-773K_rampup_2.all.bin",
        f"{folder}/Ga50Pt50_303_773K_ss_1.all.bin",
        f"{folder}/Ga50Pt50_303_773K_ss_2.all.bin",
    ]


def test_trajectory_files_one_file_per_segment(tmp_path):
    folder = tmp_path / "set2-597atoms" / "Ga0Pt100"
    folder.mkdir(parents=True)
    ss = folder / "set2_Ga0Pt100_597_ss_from_11825000.bin"
    ss.touch()
    assert trajectory_files("set2", 597, "Ga0Pt100", ("ss",), root=tmp_path) == [str(ss)]


def test_trajectory_files_1936(tmp_path):
    assert trajectory_files("set3", 1936, "Ga40Pt60", ("rampdown",), root=tmp_path) == [
        f"{tmp_path}/set3-1936atoms/set3_Ga40Pt60_1936_rampdown_consolidated.dump"]
    with pytest.raises(ValueError):
        trajectory_files("set3", 1936, "Ga40Pt60", ("rampup",), root=tmp_path)


def test_select_frames():
    assert select_frames(20000, -5000, None, 10) == list(range(15000, 20000, 10))
    assert select_frames(100, 0, 20, 10) == [0, 10, 20]
    with pytest.raises(ValueError):
        select_frames(100, 50, 10)
