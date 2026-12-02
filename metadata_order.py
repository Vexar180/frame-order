"""Use embedded chronology to propose a visually corroborated repair of a pixel path."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
import re
import struct
import sys

from encoding_candidate import solve as pixel_order
from order import describe
import numpy as np
from PIL import Image


def timestamp(value):
    if re.fullmatch(r"-?\d{1,20}(?:\.\d{1,12})?", value):
        return ("numeric", Decimal(value))
    if not re.fullmatch(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|[+-]\d\d:\d\d)?", value):
        raise ValueError("unsupported capture time")
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return ("local" if stamp.tzinfo is None else "absolute", stamp)


def fields(path):
    result = {}
    with Image.open(path) as image:
        for key, raw in image.text.items():
            name = re.sub(r"[ _-]", "", key.lower())
            if name in ("frameindex", "framenumber", "sourceframeindex", "pts",
                        "presentationtimestamp", "capturetimestamp", "capturetime", "datetimeoriginal"):
                value = str(raw).strip()
                if len(value) > 64 or name in result:
                    raise ValueError("ambiguous field")
                if name in ("frameindex", "framenumber", "sourceframeindex"):
                    if not re.fullmatch(r"\d{1,20}", value):
                        raise ValueError("invalid frame index")
                    result[name] = ("index", int(value))
                else:
                    if name == "datetimeoriginal" and re.match(r"^\d{4}:\d\d:\d\d ",value):
                        value = value[:10].replace(":", "-") + value[10:]
                    result[name] = timestamp(value)
        exif = image.getexif()
        camera = exif.get_ifd(0x8769) if 0x8769 in exif else exif
        if 36867 in camera:  # DateTimeOriginal with optional subsecond and UTC offset
            stamp = datetime.strptime(camera[36867], "%Y:%m:%d %H:%M:%S")
            fraction = camera.get(37521, "0")
            if not re.fullmatch(r"\d{1,12}", fraction):
                raise ValueError("invalid EXIF subseconds")
            offset = camera.get(36881)
            if offset is not None:
                if not re.fullmatch(r"[+-](?:[01]\d|2[0-3]):[0-5]\d", offset):
                    raise ValueError("invalid EXIF offset")
                minutes = int(offset[1:3])*60 + int(offset[4:])
                stamp = stamp.replace(tzinfo=timezone(timedelta(minutes=minutes if offset[0]=="+" else -minutes)))
            result["exif"] = ("local" if offset is None else "absolute", (stamp, Decimal("0."+fraction)))
    return result


def proposal(directory, locked):
    rows = []
    try:
        for filename in locked:
            row = fields(directory / filename)
            if not row or (rows and row.keys() != rows[0].keys()):
                return None
            rows.append(row)
    except (OSError, ValueError, TypeError, SyntaxError, KeyError, OverflowError, AttributeError, struct.error):
        return None
    candidate = None
    columns = []
    for key in rows[0]:
        column = [row[key] for row in rows]
        if len({kind for kind, _ in column}) != 1:
            return None
        values = [value for _, value in column]
        columns.append(values)
        if len(set(values)) == len(values):
            candidate = sorted(range(len(values)), key=values.__getitem__)
    if candidate is None:
        return None
    for values in columns:
        if any(values[a] > values[b] for a,b in zip(candidate, candidate[1:])):
            return None
    return candidate


def review(directory, locked):
    if len(locked) < 3:
        return locked
    directory = Path(directory)
    candidate = proposal(directory, locked)
    if candidate is None or candidate == list(range(len(locked))):
        return locked
    # Keep edits local in the already oriented pixel path, including at the endpoints.
    if max(abs(i-j) for i,j in enumerate(candidate)) > max(1, len(locked)//8):
        return locked
    features = np.stack([describe(directory/name)[0] for name in locked])
    def costs(path):
        return [np.linalg.norm(path[lag:]-path[:-lag],axis=1).sum(dtype=np.float64) for lag in (1,2)]
    before, before_two = costs(features)
    after, after_two = costs(features[candidate])
    if after < .99*before and after_two <= before_two:
        return [locked[i] for i in candidate]
    return locked


def solve(directory):
    from rife.thumbnails import thumbnail_cache
    with thumbnail_cache():
        ordered = review(directory, pixel_order(directory))
        if len(ordered) < 4:
            return ordered
        from rife.refinement import refine
        return refine(Path(directory), ordered)


if __name__ == "__main__":
    for name in solve(sys.argv[1] if len(sys.argv)>1 else "/frames"):
        print(name)
