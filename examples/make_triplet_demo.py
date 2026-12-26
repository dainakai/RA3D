"""Write a small linked recording with two mergers and one projected crossing."""

import argparse
import csv
from pathlib import Path


def recording(delay, *, overlap=False):
    """Use pixel coordinates, one-based slices, 10 µm pixels and 100 µm between slices."""
    if delay not in (0, 1, 2):
        raise ValueError("Choose a child delay of 0, 1 or 2 frames")
    tracks, truth = [], []
    for event, frame, x, y, z, small, large, speed, missing in [
        (1, 36, 260, 340, 303, 10.0, 14.0, 3.0, 0),
        (2, 92, 720, 640, 703, 11.0, 15.0, 6.0, delay),
    ]:
        share = small**3 / (small**3 + large**3)
        child = (small**3 + large**3) ** (1 / 3)
        first = event * 10 + 1
        obscured = overlap and event == 1
        for dt in range(-36, 36):
            t, cy = frame + dt, y + speed * dt
            if dt < 0:
                # At contact the surfaces meet. Keep the shared volume center on the child's path.
                separation = (small + large) / 2 - 1.5 * dt
                if not obscured or dt < -2:
                    tracks.append((first, t, x - (1 - share) * separation, cy, z, small))
                # A partial overlap biases the last size estimate before contact.
                measured = large + 1.5 if obscured and dt == -1 else large
                tracks.append((first + 1, t, x + share * separation, cy, z, measured))
            elif dt >= missing:
                if obscured and dt == 0:
                    continue
                child_id = first + 1 if obscured else first + 2
                tracks.append((child_id, t, x, cy, z, child))
        truth.append((event, frame, x * 10, y * 10, (z - 1) * 100))
    for frame in range(128):
        # These paths cross in the image at frame 64 but remain 6 mm apart in depth.
        tracks.append((31, frame, 500 + 2 * (frame - 64), 500, 470, 9.0))
        tracks.append((32, frame, 500 - 2 * (frame - 64), 500, 530, 13.0))
    return sorted(tracks), truth


def make_demo(output, delay=2, *, overlap=False, physical=False):
    tracks, truth = recording(delay, overlap=overlap)
    header = ["track_id", "frame", "x", "y", "z", "diameter_px"]
    if physical:
        header = ["track_id", "frame", "x_um", "y_um", "z_um", "diameter_um"]
        tracks = [(i, f, x * 10, y * 10, (z - 1) * 100, d * 10) for i, f, x, y, z, d in tracks]
    output.mkdir(parents=True, exist_ok=False)
    for name, header, rows in [
        ("tracks.csv", header, tracks),
        ("truth.csv", ["collision_event_id", "frame", "x_um", "y_um", "z_um"], truth),
    ]:
        with (output / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
    print(f"Wrote {len(tracks)} observations and {len(truth)} labeled contacts to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New directory for both CSV files")
    parser.add_argument(
        "--physical", action="store_true", help="Write micrometres with a local Z origin of zero"
    )
    parser.add_argument(
        "--delay", default=2, type=int, choices=[0, 1, 2], help="Missing observations of the second child"
    )
    parser.add_argument(
        "--overlap",
        action="store_true",
        help="Hide observations at the first merger and continue the large parent's ID on the child",
    )
    make_demo(**vars(parser.parse_args()))
