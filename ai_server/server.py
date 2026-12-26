import os, cv2, time, json, threading, numpy as np
from collections import defaultdict
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from .config import *
from .tracker import zones_config, get_zone_type, save_zones_config
from .lameness import LamenessRecord
from .analytics import analytics_loop
from .live import open_cap, live_worker

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"

class State:
    training_mode, live_running, cam = False, False, "cam1_main"
    jpeg, frame_id, lock = None, 0, threading.Lock()
    model = None
    model_lock = threading.Lock()
    model_busy = False
    cur = {"total": 0, "standing": 0, "stall_stand": 0, "active": 0, "eating": 0, "lying": 0, "cci": 0.0, "cci_state": "ok", "updated": "-"}
    daily = {"date": "", "samples": 0, "sum_tot": 0, "sum_st": 0, "sum_eat": 0, "sum_ly": 0, "sum_st_stall": 0, "sum_ly_stall": 0, "sum_cci": 0.0, "sum_cci_count": 0}
    milkings = []
    empty_since = None
    heatmap_buffer: dict[str, list] = defaultdict(list)
    heatmap_archive: dict[str, list] = defaultdict(list)
    heatmap_date: str = ""
    last_heatmap_save: float = 0
    lame_tracker: dict[int, LamenessRecord] = {}
    lame_buffer: dict[int, list] = defaultdict(list)
    lame_crops: dict[int, bytes] = {}
    lame_video_buffers: dict[int, list] = defaultdict(list)
    lame_last_save: float = 0
    lying_passage_counter: dict[str, int] = defaultdict(int)
    lying_passage_box: dict[str, tuple] = {}
    alerts: dict[str, dict] = {}
    alert_next_id: int = 1

def load_data(st):
    os.makedirs(LAME_VIDEO_DIR, exist_ok=True)
    os.makedirs(ALERT_IMG_DIR, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    if os.path.exists(STATS_FILE):
        try:
            d = json.load(open(STATS_FILE))
            if d.get("date") == today:
                for k in ["sum_st_stall", "sum_ly_stall", "sum_cci", "sum_cci_count"]: d.setdefault(k, 0)
                st.daily = d
        except: pass
    if st.daily["date"] != today:
        st.daily = {"date": today, "samples": 0, "sum_tot": 0, "sum_st": 0, "sum_eat": 0, "sum_ly": 0, "sum_st_stall": 0, "sum_ly_stall": 0, "sum_cci": 0.0, "sum_cci_count": 0}
    if os.path.exists(MILKING_FILE):
        try: st.milkings = json.load(open(MILKING_FILE))
        except: pass
    if os.path.exists(HEATMAP_FILE):
        try:
            h = json.load(open(HEATMAP_FILE))
            if h.get("date") == today:
                st.heatmap_date = today
                for cam, pts in h.get("data", {}).items(): st.heatmap_archive[cam] = pts
        except: pass
    if os.path.exists(LAME_FILE):
        try:
            for r in json.load(open(LAME_FILE)):
                if r.get("resolved"): continue
                r.setdefault("clip_path", ""); r.setdefault("crop_path", "")
                st.lame_tracker[r["cow_id"]] = LamenessRecord(**r)
        except: pass
    if os.path.exists(ALERTS_FILE):
        try:
            st.alerts = json.load(open(ALERTS_FILE))
            mids = [int(k) for k in st.alerts.keys() if k.isdigit()]
            if mids: st.alert_next_id = max(mids) + 1
        except: pass

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def cors(self): self.send_header("Access-Control-Allow-Origin", "*"); self.send_header("Cache-Control", "no-store")
    def do_GET(self):
        p = urlparse(self.path); qs = parse_qs(p.query); cam = qs.get("cam", ["cam1_main"])[0]
        st = self.server._state
        if p.path == "/start":
            st.training_mode = False
            while st.model_busy:
                time.sleep(0.1)
            if st.live_running: st.cam = cam
            else: st.cam, st.live_running = cam, True; threading.Thread(target=live_worker, args=(st,), daemon=True).start()
            self.send_response(200); self.cors(); self.end_headers()
        elif p.path == "/stop": st.live_running = False; self.send_response(200); self.cors(); self.end_headers()
        elif p.path == "/training":
            st.training_mode = qs.get("enable", ["1"])[0] == "1"
            if st.training_mode: st.live_running = False
            self.send_response(200); self.cors(); self.end_headers()
        elif p.path == "/stats":
            s = max(1, st.daily["samples"])
            av_ly = st.daily["sum_ly_stall"] / s if s > 0 else 0
            av_st = st.daily["sum_st_stall"] / s if s > 0 else 0
            av_st_all = st.daily["sum_st"] / s if s > 0 else 0
            stall_d = av_ly + av_st
            avg_cci = round((av_ly / max(1, stall_d)) * 100, 1) if stall_d > 0 else 0.0
            wc = round(st.daily["sum_cci"] / max(1, st.daily["sum_cci_count"]), 1) if st.daily["sum_cci_count"] > 0 else 0.0
            av_tot = st.daily["sum_tot"]/s if s > 0 else 1
            h24 = 24.0
            avg = {"total": round(av_tot, 1), "standing": round(av_st_all, 1), "eating": round(st.daily["sum_eat"]/s, 1), "lying": round(st.daily["sum_ly"]/s, 1), "cci": avg_cci, "hours_lying": round(h24*(av_ly/av_tot) if av_tot>0 else 0,1), "hours_standing": round(h24*(av_st/av_tot) if av_tot>0 else 0,1), "hours_eating": round(h24*(st.daily["sum_eat"]/s/av_tot) if av_tot>0 else 0,1), "stall_pct": round(st.daily["sum_st_stall"]/max(1, st.daily["sum_st"])*100,1), "win_cci": wc, "win_samples": st.daily["sum_cci_count"]}
            cur_m = round((time.time() - st.empty_since)/60, 1) if st.empty_since else 0
            self.send_response(200); self.cors(); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps({"training_mode": st.training_mode, "live": st.live_running, "cur": st.cur, "avg": avg, "milkings": st.milkings, "cur_milking_min": cur_m}).encode())
        elif p.path == "/heatmap":
            fc = qs.get("cam", [None])[0]; sm = qs.get("summary", ["0"])[0] == "1"
            now = time.time(); cut = now - 86400
            if sm:
                gt = {"standing": 0, "eating": 0, "lying": 0}; ct = {}
                for c in CAMS:
                    if fc and c != fc: continue
                    pts = [p for p in st.heatmap_archive.get(c, []) if p["ts"] > cut]
                    if not pts: continue
                    ct[c] = {"standing": 0, "eating": 0, "lying": 0}
                    for p in pts:
                        cl = p["cls"]
                        if cl in ct[c]: ct[c][cl] += p["count"]; gt[cl] += p["count"]
                gr = sum(gt.values()) or 1; data = {}
                for c, ct2 in ct.items(): data[c] = {k: {"total": v, "pct": round(v/gr*100, 1)} for k, v in ct2.items()}
                data["_section"] = {k: {"total": v, "pct": round(v/gr*100, 1)} for k, v in gt.items()}
            else:
                data = {}
                for c in CAMS:
                    if fc and c != fc: continue
                    pts = [p for p in st.heatmap_archive.get(c, []) if p["ts"] > cut]
                    if pts: data[c] = pts
            self.send_response(200); self.cors(); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps(data).encode())
        elif p.path == "/lameness":
            ll = []
            for rec in st.lame_tracker.values():
                if time.time() - rec.last_seen > 86400: continue
                ll.append({"cow_id": rec.cow_id, "cam": rec.cam, "first_detected": datetime.fromtimestamp(rec.first_detected).strftime("%m-%d %H:%M"), "last_seen": datetime.fromtimestamp(rec.last_seen).strftime("%m-%d %H:%M"), "avg_hump": round(rec.avg_hump,1), "peak_hump": round(rec.peak_hump,1), "samples": rec.samples, "has_clip": bool(rec.clip_path)})
            ll.sort(key=lambda x: x["peak_hump"], reverse=True)
            self.send_response(200); self.cors(); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps({"count": len(ll), "cows": ll}).encode())
        elif p.path == "/lame_video":
            cid = qs.get("id", [None])[0]
            try: cid = int(cid) if cid else None
            except: cid = None
            cp = st.lame_tracker[cid].clip_path if cid and cid in st.lame_tracker else None
            if cp and os.path.exists(os.path.join(LAME_VIDEO_DIR, cp)):
                with open(os.path.join(LAME_VIDEO_DIR, cp), "rb") as f: video = f.read()
                self.send_response(200); self.send_header("Content-Type", "video/mp4"); self.send_header("Cache-Control", "max-age=3600"); self.end_headers(); self.wfile.write(video)
            else: self.send_response(404); self.end_headers()
        elif p.path == "/lame_crop":
            cid = qs.get("id", [None])[0]
            try: cid = int(cid) if cid else None
            except: cid = None
            cp = st.lame_tracker[cid].crop_path if cid and cid in st.lame_tracker else None
            if cp and os.path.exists(os.path.join(LAME_VIDEO_DIR, cp)):
                with open(os.path.join(LAME_VIDEO_DIR, cp), "rb") as f: crop = f.read()
                self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.send_header("Cache-Control", "max-age=3600"); self.end_headers(); self.wfile.write(crop)
            else: self.send_response(404); self.end_headers()
        elif p.path == "/alerts":
            sa = sorted(st.alerts.values(), key=lambda x: x.get("ts", 0), reverse=True)
            self.send_response(200); self.cors(); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps({"count": len(sa), "alerts": sa}).encode())
        elif p.path == "/resolve_alert":
            try: aid = str(int(qs.get("id", [0])[0]))
            except: aid = None
            if aid and aid in st.alerts:
                st.alerts[aid]["resolved"] = True; json.dump(st.alerts, open(ALERTS_FILE, "w"))
                self.send_response(200); self.cors(); self.end_headers()
            else: self.send_response(400); self.end_headers()
        elif p.path == "/alert_img":
            img = qs.get("img", [None])[0]
            if img and os.path.exists(os.path.join(ALERT_IMG_DIR, img)):
                with open(os.path.join(ALERT_IMG_DIR, img), "rb") as f:
                    self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.end_headers(); self.wfile.write(f.read())
            else: self.send_response(404); self.end_headers()
        elif p.path == "/zone_config":
            cam = qs.get("cam", [None])[0]
            if cam and cam in zones_config:
                self.send_response(200); self.cors(); self.send_header("Content-Type", "application/json"); self.end_headers()
                self.wfile.write(json.dumps({"cam": cam, "line": zones_config[cam].get("line", []), "labels": ZONE_LABELS}).encode())
            else: self.send_response(400); self.end_headers()
        elif p.path == "/zone_frame":
            cam = qs.get("cam", [None])[0]
            if cam and cam in zones_config:
                cap = open_cap(cam); ret, frame = cap.read(); cap.release()
                if ret and frame is not None:
                    line = zones_config[cam].get("line", [])
                    if len(line) >= 4:
                        h, w = frame.shape[:2]
                        cv2.line(frame, (int(line[0]*w), int(line[1]*h)), (int(line[2]*w), int(line[3]*h)), (0, 255, 0), 3)
                    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if ok: self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(buf.tobytes())
                    else: self.send_response(500); self.end_headers()
                else: self.send_response(500); self.end_headers()
            else: self.send_response(400); self.end_headers()
        elif p.path in ("/", "/dashboard"):
            try:
                with open("/home/sergey/cowdetector/ai_server_repo/dashboard.html", "rb") as f:
                    self.send_response(200); self.cors(); self.send_header("Content-Type", "text/html; charset=utf-8"); self.end_headers(); self.wfile.write(f.read())
            except: self.send_response(404); self.end_headers()
        elif p.path == "/logo":
            try:
                with open("/home/sergey/cowdetector/stream/logo.jpg", "rb") as f: logo = f.read()
                self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.send_header("Cache-Control", "max-age=86400"); self.end_headers(); self.wfile.write(logo)
            except: self.send_response(404); self.end_headers()
        elif p.path == "/video_feed":
            self.send_response(200); self.cors(); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME"); self.end_headers()
            last, deadline = -1, time.time() + 15
            try:
                while st.live_running and not st.training_mode:
                    with st.lock: fid, jpg = st.frame_id, st.jpeg
                    if jpg and fid != last:
                        last = fid; deadline = time.time() + 15
                        self.wfile.write(b"--FRAME\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                    elif time.time() > deadline:
                        break
                    time.sleep(0.03)
            except: pass
    def do_OPTIONS(self):
        self.send_response(200); self.send_header("Access-Control-Allow-Origin", "*"); self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS"); self.send_header("Access-Control-Allow-Headers", "Content-Type"); self.end_headers()
    def do_POST(self):
        p = urlparse(self.path); st = self.server._state
        if p.path == "/save_zones":
            try:
                body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
                data = json.loads(body)
                save_zones_config(data.get("cam"), data.get("line"))
                self.send_response(200); self.cors(); self.end_headers()
            except: self.send_response(400); self.end_headers()

def main():
    st = State()
    load_data(st)
    server = ThreadingHTTPServer(("0.0.0.0", 8890), Handler)
    server._state = st
    threading.Thread(target=analytics_loop, args=(st,), daemon=True).start()
    try: server.serve_forever()
    except: pass