import json
import random
from contextlib import nullcontext
from types import SimpleNamespace

from PIL import Image

from vlmrm.cli import sample_images


def test_sampling_is_independent_of_directory_order(tmp_path, monkeypatch):
    img_dir = tmp_path / "fixture" / "img"
    img_dir.mkdir(parents=True)
    filenames = ["one.png", "two.png", "three.png", "four.png", "five.png"]
    for index, filename in enumerate(filenames):
        Image.new("RGB", (4, 4), (index, 0, 0)).save(img_dir / filename)

    config = json.dumps(
        {
            "dataset_id": "fixture",
            "base_path": str(tmp_path),
            "sample_size": 3,
            "grid_width": 3,
            "seed": 33,
        }
    )
    monkeypatch.setattr(Image.Image, "show", lambda self: None)
    monkeypatch.setattr(sample_images, "get_run_hash", lambda: "fixture")
    ordering = iter((filenames, reversed(filenames)))

    def scan(_path):
        return nullcontext(
            SimpleNamespace(name=filename, is_file=lambda: True)
            for filename in next(ordering)
        )

    monkeypatch.setattr(sample_images, "os", SimpleNamespace(scandir=scan))
    before = random.getstate()
    results = []
    for _ in range(2):
        sample_images.sample_images(config)
        with Image.open(img_dir.parent / "img_sample_fixture.png") as output:
            results.append(output.tobytes())

    assert results[0] == results[1]
    assert random.getstate() == before
