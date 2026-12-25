import os, json, numpy as np
from collections import defaultdict
from .config import CAMS, ZONES_FILE

zones_config = {}

def load_zones():
    global zones_config
    default = {}
    if os.path.exists(ZONES_FILE):
        try:
            z = json.load(open(ZONES_FILE))
            for cam in CAMS:
                if cam in z and isinstance(z[cam], dict) and "line" in z[cam]:
                    default[cam] = z[cam]
        except: pass
    for cam in CAMS:
        if cam not in default:
            default[cam] = {"line": []}
    zones_config.clear()
    zones_config.update(default)

def get_zone_type(cam, cx, cy, fw, fh):
    line = zones_config.get(cam, {}).get("line", [])
    if len(line) < 4: return 1
    lx1, ly1, lx2, ly2 = line
    lx1 *= fw; ly1 *= fh; lx2 *= fw; ly2 *= fh
    cross = (lx2 - lx1) * (cy - ly1) - (ly2 - ly1) * (cx - lx1)
    return 0 if cross < 0 else 1

def save_zones_config(cam, line):
    if cam not in zones_config: return False
    zones_config[cam] = {"line": line}
    json.dump(zones_config, open(ZONES_FILE, "w"))
    return True

load_zones()