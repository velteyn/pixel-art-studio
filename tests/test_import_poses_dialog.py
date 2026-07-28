"""Tests for pixel_studio.gui.import_poses_dialog helper functions."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from pixel_studio.gui.import_poses_dialog import _find_paired_files


@pytest.fixture
def paired_dir(tmp_path: Path) -> Path:
    d = tmp_path / "sprites"
    d.mkdir()

    Image.new("RGBA", (64, 64), (255, 0, 0, 255)).save(d / "walkOpenpose.png")
    Image.new("RGBA", (64, 64), (0, 255, 0, 255)).save(d / "walkDepth.png")
    Image.new("RGBA", (64, 64), (0, 0, 255, 255)).save(d / "runOpenpose.png")
    Image.new("RGBA", (64, 64), (255, 255, 0, 255)).save(d / "runDepth.png")
    Image.new("RGBA", (64, 64), (128, 128, 128, 255)).save(d / "idleOpenPose.png")

    return d


@pytest.fixture
def unpaired_dir(tmp_path: Path) -> Path:
    d = tmp_path / "sprites_unpaired"
    d.mkdir()

    Image.new("RGBA", (64, 64), (255, 0, 0, 255)).save(d / "walkOpenpose.png")
    Image.new("RGBA", (64, 64), (0, 0, 255, 255)).save(d / "runOpenpose.png")

    return d


@pytest.fixture
def empty_dir(tmp_path: Path) -> Path:
    d = tmp_path / "empty"
    d.mkdir()
    return d


class TestFindPairedFiles:
    def test_finds_pairs(self, paired_dir: Path) -> None:
        results = _find_paired_files(paired_dir)
        assert len(results) >= 3

    def test_pairs_have_openpose(self, paired_dir: Path) -> None:
        results = _find_paired_files(paired_dir)
        for item in results:
            assert item[0].suffix == ".png"

    def test_paired_files_match(self, paired_dir: Path) -> None:
        results = _find_paired_files(paired_dir)
        paired = [(op, dp) for op, dp in results if dp is not None]
        assert len(paired) >= 2

    def test_unpaired_files(self, unpaired_dir: Path) -> None:
        results = _find_paired_files(unpaired_dir)
        assert len(results) == 2
        for op, dp in results:
            assert dp is None

    def test_empty_directory(self, empty_dir: Path) -> None:
        results = _find_paired_files(empty_dir)
        assert len(results) == 0

    def test_case_insensitive(self, tmp_path: Path) -> None:
        d = tmp_path / "case_test"
        d.mkdir()
        Image.new("RGBA", (64, 64), (255, 0, 0, 255)).save(d / "walkOPENPOSE.png")
        Image.new("RGBA", (64, 64), (0, 255, 0, 255)).save(d / "walkDEPTH.png")
        results = _find_paired_files(d)
        paired = [(op, dp) for op, dp in results if dp is not None]
        assert len(paired) == 1

    def test_different_naming_conventions(self, tmp_path: Path) -> None:
        d = tmp_path / "naming_test"
        d.mkdir()
        Image.new("RGBA", (64, 64), (255, 0, 0, 255)).save(d / "punch_OP.png")
        Image.new("RGBA", (64, 64), (0, 255, 0, 255)).save(d / "punch_DP.png")
        results = _find_paired_files(d)
        paired = [(op, dp) for op, dp in results if dp is not None]
        assert len(paired) == 1
