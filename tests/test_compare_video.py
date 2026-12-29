import numpy as np
from PIL import Image, ImageColor

from forceres.scripts.compare_video import GAP, GREEN, HEADER, PANEL, RED, save_gif, side_by_side


def film(n: int, value: int) -> list[np.ndarray]:
    return [np.full((8, 8, 3), value + 10 * t, np.uint8) for t in range(n)]


def test_the_short_film_waits_on_its_last_image(tmp_path):
    films = [("a", film(11, 0), "failed"), ("b", film(5, 100), "solved")]
    images = side_by_side(films, every=2, hold=3)
    assert len(images) == 5 + 3  # steps 0, 2, 4, 6, 8 and the last one held
    middle = HEADER + PANEL // 2
    right = PANEL + GAP + PANEL // 2
    assert [im.getpixel((PANEL // 2, middle))[0] for im in images] == [
        0,
        20,
        40,
        60,
        80,
        100,
        100,
        100,
    ]
    assert [im.getpixel((right, middle))[0] for im in images] == [100, 120] + [140] * 6

    save_gif(images, tmp_path / "x.gif", 10)
    with Image.open(tmp_path / "x.gif") as gif:
        assert gif.size == images[0].size and gif.info["duration"] == 100
        gif.seek(gif.n_frames - 1)
        used = {colour for _, colour in gif.convert("RGB").getcolors(1 << 20)}
    for wanted in (GREEN, RED):  # "solved" and "failed" keep their colours
        wanted = np.array(ImageColor.getrgb(wanted))
        assert min(np.abs(wanted - colour).max() for colour in used) < 12
