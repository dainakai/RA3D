"""Offline visual review with reconstructed event movies and durable annotations."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
from pathlib import Path
import secrets
import sqlite3
import threading

import numpy as np
import pandas as pd
from flask import Flask, abort, jsonify, render_template, request, send_file, session

from .io import read_table, require_columns, require_integer, require_unique, json_value
from .triplet_support import SUGGESTED, validate_suggestions
from .triplet_onset import ONSET_COLUMNS
from .triplets import TRIPLET_IDS
from .tracks import read_tracks
from ._core.track_images import (
    EventSpec,
    choose_center,
    point_at,
    crop_with_mean_padding,
    normalize_crop,
    finite_float,
)

LABELS = ("collision", "noncollision", "ambiguous")


_PAIR = (("vanished", "vanished_track_id"), ("survivor", "survivor_track_id"))
_TRIPLE = tuple(zip(("small_parent", "large_parent", "child"), TRIPLET_IDS, strict=True))
_TRACK_KEYS = [*(k for _, k in _PAIR), *TRIPLET_IDS, *("suggested_" + k for k in TRIPLET_IDS)]
_COLORS = ("#f6c453", "#56cfe1", "#a6e48c")


def _uses_child(row):
    if "triplet_action" in row:
        return row["triplet_action"] in ("localized", "added")
    return row.get("child_track_id") is not None


def _segment(values, role, center):
    """An ID can pass from a parent to the child. Display its two roles on opposite sides."""
    if role == "child":
        return values.loc[values.frame >= center]
    if role in ("small_parent", "large_parent"):
        return values.loc[values.frame < center]
    return values


def _review_geometry(event):
    if _uses_child(event):
        return int(event.get("child_frame", event["candidate_frame"])), _TRIPLE
    return int(event["candidate_frame_raw"]), _PAIR


def _later_observation(event):
    """Show a second set of measurements without replacing the reviewed contact."""
    if event.get("suggested_identity_score") is None:
        return None
    later = {**event, **{key.removeprefix("suggested_"): event[key] for key in SUGGESTED}}
    # A trajectory pair may have a supporting triplet with a different time.
    # The alternate view always shows that triplet's observations.
    later.pop("triplet_action", None)
    later.update(review_frame=int(later["child_frame"]), review_triplet=True)
    return later


def _movie_name(row, *, later=False):
    key = row["candidate_id"]
    if later:
        observations = tuple(int(row[k]) for k in [*TRIPLET_IDS, "parent_frame", "child_frame"])
        key = repr(("later", key, observations))
    return hashlib.sha256(key.encode()).hexdigest() + ".gif"


def _movie_engine(acquisition, device):
    """Load the image pipeline only when the reviewer requests a new movie."""
    try:
        from .acquisition import Acquisition, Reconstructor
    except ModuleNotFoundError as exc:
        if exc.name not in {"torch", "yaml", "PIL"}:
            raise
        raise RuntimeError(
            "Movie rendering requires the full RA3D installation. Trajectory review is available."
        ) from exc
    return Reconstructor(Acquisition.load(acquisition), device)


def render_event_movie(event, tracks, reconstructor, destination, *, before=10, after=20):
    from PIL import Image, ImageDraw

    raw, roles = _review_geometry(event)
    paths = []
    for role, key in roles:
        values = tracks.loc[tracks.track_id.eq(int(event[key]))]
        values = _segment(values, role, raw).reset_index(drop=True)
        if values.empty:
            raise ValueError(f"Missing observations for the {role} track")
        paths.append(values)
    a, b = paths[:2]
    if roles == _TRIPLE:
        before = max(before, raw - int(event["parent_frame"]))
    else:
        mode = "survivor_remains" if b.frame.min() <= raw - before else "merge_to_child"
        spec = EventSpec(
            "review",
            0,
            "",
            raw,
            int(event["vanished_track_id"]),
            int(event["survivor_track_id"]),
            finite_float(event.get("vanished_diameter_um")),
            finite_float(event.get("survivor_diameter_um")),
            finite_float(event.get("score")),
            mode,
        )
    images = []
    for frame in range(raw - before, raw + after + 1):
        if frame not in reconstructor.acquisition.frames.index:
            continue
        if roles == _TRIPLE:
            # Center missing frames on a real nearby detection but mark only measured points.
            visible = paths[:2] if frame < raw else paths[2:]
            measured = [point_at(track, frame) for track in visible]
            center = max((p for p in measured if p is not None), key=lambda p: p.diameter_px, default=None)
            if center is None:
                center = point_at(b, int(event["parent_frame"])) if frame < raw else point_at(paths[2], raw)
                if center is None:
                    continue
        else:
            try:
                center = choose_center(spec, a, b, frame)
            except ValueError:
                continue
        intensity = reconstructor.intensity(frame, center.z)
        crop, x0, y0 = crop_with_mean_padding(intensity, center.x, center.y, 160)
        picture = Image.fromarray(normalize_crop(crop)).convert("RGB").resize((480, 480))
        draw = ImageDraw.Draw(picture)
        for track, color, name in zip(paths, _COLORS, "ABC"):
            point = point_at(track, frame, nearest=roles == _PAIR)
            if point is None:
                continue
            x, y = 3 * (point.x - x0), 3 * (point.y - y0)
            radius = max(5.0, 3 * point.diameter_px / 2)
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=2)
            draw.text((x + radius + 3, y), name, fill=color)
        panel = Image.new("RGB", (480, 516), "#111a25")
        panel.paste(picture, (0, 36))
        ImageDraw.Draw(panel).text(
            (12, 12), f"Frame {frame} | offset {frame - raw:+d} | z slice {center.z:.1f}", fill="white"
        )
        if frame == raw:
            ImageDraw.Draw(panel).rectangle((1, 1, 478, 514), outline="#f6c453", width=3)
        images.append(panel)
    if not images:
        raise ValueError("No synchronized image frames overlap this event")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".partial")
    images[0].save(
        temporary, format="GIF", save_all=True, append_images=images[1:], duration=90, loop=0, optimize=False
    )
    temporary.replace(destination)
    return {"frames": len(images), "path": destination.name}


def create_app(
    predictions,
    tracks,
    workspace,
    *,
    acquisition=None,
    device="cpu",
    score_column="score",
    normalized_units=None,
):
    if normalized_units is not None and acquisition is not None:
        raise ValueError("Normalized tracks use virtual coordinates. Review them without --acquisition")
    workspace = Path(workspace).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    frame = read_table(predictions).copy()
    track_table = read_tracks(tracks)
    require_columns(frame, ["candidate_frame", score_column], finite=True)
    if "triplet_action" in frame:
        if not frame.triplet_action.isin(["original", "supported", "localized", "added"]).all():
            raise ValueError("Unrecognized triplet action")
        use_child = frame.triplet_action.isin(["localized", "added"])
    else:
        use_child = pd.Series("child_track_id" in frame, index=frame.index, dtype=bool)
    if use_child.any():
        children = frame.loc[use_child]
        require_integer(children, [*TRIPLET_IDS, "parent_frame", "candidate_frame"])
        observed = "child_frame" if "child_frame" in children else "candidate_frame"
        require_integer(children, [observed])
        if (
            children.parent_frame.ge(children[observed]).any()
            or children.parent_frame.ge(children.candidate_frame).any()
        ):
            raise ValueError("Parent observations must precede the child")
        require_columns(children, ["candidate_id"])
    if (~use_child).any():
        require_integer(frame.loc[~use_child], [key for _, key in _PAIR])
    has_identities = "identity_score" in frame and score_column == "score"
    if has_identities:
        # A combined run has no triplet evidence for the original unsupported trajectory pairs.
        expected = frame.triplet_action.ne("original") if "triplet_action" in frame else use_child
        if not frame.identity_score.notna().eq(expected).all():
            raise ValueError("The identity score must be present exactly where a triplet is available")
        scores = frame.loc[expected, "identity_score"]
        if not pd.api.types.is_numeric_dtype(scores) or not scores.between(0, 1).all():
            raise ValueError("Triplet identity scores must be in [0, 1]")
    has_suggestions = False
    if any(key in frame for key in SUGGESTED):
        evidence = frame
        if "triplet_action" in frame:
            # The original trajectory estimate need not coincide with the
            # contact time used when selecting a later child observation.
            require_columns(frame, ["triplet_frame", "suggested_identity_score"])
            present = frame.suggested_identity_score.notna()
            require_integer(frame.loc[present], ["triplet_frame"])
            if frame.loc[present, "triplet_action"].eq("original").any():
                raise ValueError("A suggested observation needs a supporting triplet")
            evidence = frame.assign(candidate_frame=frame.triplet_frame)
        validate_suggestions(evidence)
        has_suggestions = has_identities and bool(frame.suggested_identity_score.notna().any())
    if score_column != "score":
        frame["score"] = frame[score_column]
    if "candidate_frame_raw" not in frame:
        frame["candidate_frame_raw"] = frame.candidate_frame
    if "candidate_id" not in frame:
        frame["candidate_id"] = [
            f"0:{int(a)}:{int(b)}:{int(f)}"
            for a, b, f in zip(frame.vanished_track_id, frame.survivor_track_id, frame.candidate_frame_raw)
        ]
    frame["candidate_id"] = frame.candidate_id.astype(str)
    require_unique(frame, ["candidate_id"])
    frame = frame.sort_values(
        ["score", "candidate_frame_raw", *[key for _, key in _PAIR if key in frame]],
        ascending=[False, True, *[True for _, key in _PAIR if key in frame]],
        kind="stable",
    ).reset_index(drop=True)
    frame["review_rank"] = np.arange(1, len(frame) + 1)
    lookup = {str(row.candidate_id): json_value(row.to_dict()) for _, row in frame.iterrows()}
    for row in lookup.values():
        row["review_frame"], roles = _review_geometry(row)
        row["review_triplet"] = roles == _TRIPLE
        # JavaScript rounds integers outside its safe range when decoding JSON.
        for key in _TRACK_KEYS:
            if row.get(key) is not None and abs(int(row[key])) >= 2**53:
                row[key] = str(int(row[key]))
        if score_column == "score" and row.get("competing_candidate_id") is not None:
            rival = lookup.get(str(row["competing_candidate_id"]))
            if rival is not None:
                row["competing_rank"] = rival["review_rank"]
    queues = {"score": list(lookup.values())}
    if has_identities:
        queues["identity"] = sorted(
            (row for row in lookup.values() if row["identity_score"] is not None),
            key=lambda row: -row["identity_score"],
        )
    by_track = {int(k): v for k, v in track_table.groupby("track_id", sort=False)}
    dbpath = workspace / "reviews.sqlite3"

    def connect():
        connection = sqlite3.connect(dbpath, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    with connect() as db:
        db.executescript("""PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS reviews(candidate_id TEXT PRIMARY KEY,label TEXT NOT NULL,note TEXT NOT NULL,updated_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY AUTOINCREMENT,candidate_id TEXT NOT NULL,label TEXT NOT NULL,note TEXT NOT NULL,updated_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);""")
        fingerprint = hashlib.sha256(
            pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()
        ).hexdigest()
        saved = db.execute("SELECT value FROM metadata WHERE key='predictions_sha256'").fetchone()
        if saved is not None and saved["value"] != fingerprint:
            raise ValueError(
                "This review workspace belongs to different predictions; choose another workspace"
            )
        db.execute("INSERT OR IGNORE INTO metadata VALUES('predictions_sha256',?)", (fingerprint,))
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=secrets.token_hex(32),
        MAX_CONTENT_LENGTH=64 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Strict",
    )
    render_lock = threading.Lock()
    engine = None

    def event(event_id):
        if event_id not in lookup:
            abort(404)
        return lookup[event_id]

    @app.before_request
    def local_and_csrf():
        host = request.host.split(":")[0]
        if host not in {"127.0.0.1", "localhost", "[", "::1"}:
            abort(403)
        if request.method == "POST":
            if not secrets.compare_digest(request.headers.get("X-CSRF-Token", ""), session.get("csrf", "!")):
                abort(403)
            if not request.is_json:
                abort(415)

    @app.after_request
    def headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'"
        )
        return response

    @app.get("/")
    def index():
        session["csrf"] = session.get("csrf", secrets.token_hex(24))
        return render_template(
            "review.html",
            csrf=session["csrf"],
            has_images=bool(acquisition),
            has_identities=has_identities,
            has_suggestions=has_suggestions,
        )

    @app.get("/api/events")
    def events():
        label = request.args.get("label", "all")
        order = request.args.get("order", "score")
        later_only = request.args.get("later_only", "0")
        if later_only not in ("0", "1") or (later_only == "1" and not has_suggestions):
            abort(400)
        if label not in {"all", "unreviewed", *LABELS} or order not in queues:
            abort(400)
        try:
            offset = max(0, int(request.args.get("offset", 0)))
            limit = min(100, max(1, int(request.args.get("limit", 40))))
            cutoff = request.args.get("min_score")
            minimum = float(cutoff) if cutoff else None
        except ValueError:
            abort(400)
        if minimum is not None and (not has_identities or not 0 <= minimum <= 1):
            abort(400)
        with connect() as db:
            reviews = {row["candidate_id"]: dict(row) for row in db.execute("SELECT * FROM reviews")}
        selected = []
        for row in queues[order]:
            if later_only == "1" and row.get("suggested_identity_score") is None:
                continue
            if minimum is not None and row["score"] < minimum:
                continue
            review = reviews.get(row["candidate_id"])
            status = review["label"] if review else "unreviewed"
            if label == "all" or label == status:
                selected.append(row)
        counts = {k: sum(r["label"] == k for r in reviews.values()) for k in LABELS}
        return jsonify(
            {
                "events": [
                    {**row, "review": reviews.get(row["candidate_id"])}
                    for row in selected[offset : offset + limit]
                ],
                "filtered": len(selected),
                "total": len(frame),
                "reviewed": len(reviews),
                "counts": counts,
                "has_images": bool(acquisition),
            }
        )

    def observation(row, *, later=False):
        center, roles = _review_geometry(row)
        parts = []
        for role, key in roles:
            values = by_track.get(int(row[key]))
            if values is None:
                continue
            values = _segment(values.loc[values.frame.between(center - 30, center + 30)], role, center)
            parts.append(
                {
                    "role": role,
                    "track_id": int(row[key]),
                    "points": json_value(values[["frame", "x", "y", "z", "diameter_px"]].to_dict("records")),
                }
            )
        filename = _movie_name(row, later=later)
        return {
            "event": row,
            "tracks": parts,
            "normalized_units": vars(normalized_units) if normalized_units is not None else None,
            "movie_url": "/media/" + filename,
            "has_movie": (workspace / "media" / filename).is_file(),
        }

    @app.get("/api/events/<event_id>")
    def detail(event_id):
        row = event(event_id)
        result = observation(row)
        later = _later_observation(row) if has_suggestions else None
        if later is not None:
            result["later"] = observation(later, later=True)
        with connect() as db:
            review = db.execute("SELECT * FROM reviews WHERE candidate_id=?", (event_id,)).fetchone()
        return jsonify({**result, "review": dict(review) if review else None})

    @app.post("/api/events/<event_id>/review")
    def save(event_id):
        event(event_id)
        data = request.get_json()
        label = data.get("label")
        note = data.get("note", "")
        if label not in LABELS or not isinstance(note, str) or len(note) > 4000:
            abort(400)
        stamp = datetime.now(timezone.utc).isoformat()
        with connect() as db:
            db.execute(
                "INSERT INTO reviews VALUES(?,?,?,?) ON CONFLICT(candidate_id) DO UPDATE SET label=excluded.label,note=excluded.note,updated_at=excluded.updated_at",
                (event_id, label, note, stamp),
            )
            db.execute(
                "INSERT INTO history(candidate_id,label,note,updated_at) VALUES(?,?,?,?)",
                (event_id, label, note, stamp),
            )
        return jsonify({"saved": True, "candidate_id": event_id, "label": label, "updated_at": stamp})

    @app.post("/api/events/<event_id>/render")
    def render(event_id):
        nonlocal engine
        row = event(event_id)
        view = request.args.get("observation", "original")
        if view not in ("original", "later"):
            abort(400)
        if view == "later":
            row = _later_observation(row) if has_suggestions else None
            if row is None:
                return jsonify({"error": "No later child observation for this candidate."}), 400
        if not acquisition:
            return jsonify({"error": "No acquisition was supplied; trajectory review is available."}), 400
        path = workspace / "media" / _movie_name(row, later=view == "later")
        try:
            with render_lock:
                if not path.exists():
                    if engine is None:
                        engine = _movie_engine(acquisition, device)
                    render_event_movie(row, track_table, engine, path)
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"url": "/media/" + path.name})

    @app.get("/media/<filename>")
    def media(filename):
        stem = Path(filename).stem
        if len(stem) != 64 or any(c not in "0123456789abcdef" for c in stem) or not filename.endswith(".gif"):
            abort(404)
        path = workspace / "media" / filename
        if not path.is_file():
            abort(404)
        return send_file(path, mimetype="image/gif")

    @app.get("/export.csv")
    def export():
        with connect() as db:
            reviews = pd.read_sql_query("SELECT * FROM reviews ORDER BY candidate_id", db)
        fields = [
            "candidate_id",
            "vanished_track_id",
            "survivor_track_id",
            *TRIPLET_IDS,
            "parent_frame",
            "child_frame",
            "triplet_frame",
            "triplet_action",
            "supporting_base_id",
            "score_before_competition",
            "competing_candidate_id",
            "competing_score",
            "candidate_frame_raw",
            "candidate_frame",
            "score",
            "identity_score",
            *ONSET_COLUMNS,
            *SUGGESTED,
        ]
        keys = frame[[key for key in fields if key in frame]]
        output = keys.merge(reviews, on="candidate_id", how="inner", validate="one_to_one")
        data = io.BytesIO(output.to_csv(index=False).encode())
        return send_file(
            data, mimetype="text/csv", as_attachment=True, download_name="ra3d-review-labels.csv"
        )

    return app
