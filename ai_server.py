import os, cv2, time, json, threading, numpy as np
from collections import defaultdict, deque
from dataclasses import dataclass

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from ultralytics import YOLO

MODEL_PATH = "/home/sergey/cowdetector/cow_detector_ai/runs/pose/train-13/weights/best.pt"
STATS_FILE = "/home/sergey/cowdetector/ai_stream/daily_stats.json"
MILKING_FILE = "/home/sergey/cowdetector/ai_stream/milking_log.json"
HEATMAP_FILE = "/home/sergey/cowdetector/ai_stream/heatmap_daily.json"
CAMS = ["cam1_main", "cam2_main", "cam3_main", "cam4_main"]
EDGES = [(0,1),(1,2),(2,3),(3,4),(4,5),(3,6)]
COLORS = [(0,255,255),(0,165,255),(255,0,255),(255,255,0),(255,100,100),(100,255,100),(0,0,255)]

ZONES_FILE = "/home/sergey/cowdetector/ai_stream/zones_config.json"
ZONE_LABELS = {0: "стойло", 1: "активность"}
ZONE_COLORS = {0: (0, 200, 0), 1: (200, 50, 50)}

def load_zones():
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
    return default

zones_config = load_zones()

def get_zone_type(cam, cx, cy, fw, fh):
    line = zones_config.get(cam, {}).get("line", [])
    if len(line) < 4: return 1
    lx1, ly1, lx2, ly2 = line
    lx1 *= fw; ly1 *= fh; lx2 *= fw; ly2 *= fh
    cross = (lx2 - lx1) * (cy - ly1) - (ly2 - ly1) * (cx - lx1)
    return 0 if cross < 0 else 1  # above line = stall

LAME_VIDEO_DIR = "/home/sergey/cowdetector/ai_stream/lameness_clips/"
os.makedirs(LAME_VIDEO_DIR, exist_ok=True)
LAME_FILE = "/home/sergey/cowdetector/ai_stream/lameness_log.json"
LAME_ARCHIVE_DAYS = 14
ALERTS_FILE = "/home/sergey/cowdetector/ai_stream/alerts.json"
ALERT_IMG_DIR = "/home/sergey/cowdetector/ai_stream/alert_images/"
os.makedirs(ALERT_IMG_DIR, exist_ok=True)

# Spine keypoints: 0-1-2-3-4-5 along the back, 3-6 for side branch
# Hump index: deviation of midpoint (kpt 1..4) from straight line (kpt0→kpt5)
def compute_hump_index(kpts_xy, kpts_conf, min_conf=0.35):
    if len(kpts_xy) < 7:
        return None
    pts = []
    for i in range(7):
        x, y = kpts_xy[i]
        c = kpts_conf[i] if kpts_conf is not None and i < len(kpts_conf) else 1.0
        if x > 0 and y > 0 and c >= min_conf:
            pts.append((x, y))
    if len(pts) < 4:
        return None
    # use first (withers) and last (tail) points as baseline
    x0, y0 = pts[0]
    x1, y1 = pts[-1]
    baseline_len = np.hypot(x1 - x0, y1 - y0)
    if baseline_len < 10:
        return None
    # max perpendicular distance from line (x0,y0)-(x1,y1) among middle points
    max_dist = 0.0
    for (x, y) in pts[1:-1]:
        dist = abs((x1 - x0) * (y0 - y) - (x0 - x) * (y1 - y0)) / baseline_len
        if dist > max_dist:
            max_dist = dist
    # side silhouette: if cow is side-on, the spine keypoints span most of the bbox width
    return max_dist / baseline_len * 100.0  # hump index in %

def is_side_view(kpts_xy, bbox):
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    if bw < 10 or bh < 10:
        return False
    # collect visible spine x coords
    xs = [p[0] for p in kpts_xy if p[0] > 0 and p[1] > 0]
    if len(xs) < 4:
        return False
    spine_span = max(xs) - min(xs)
    # side view: spine span is > 40% of bbox width
    return spine_span > bw * 0.4

class LamenessRecord:
    cow_id: int
    cam: str
    first_detected: float
    last_seen: float
    avg_hump: float
    peak_hump: float
    samples: int
    clip_path: str = ""
    crop_path: str = ""
    resolved: bool = False

class State:
    training_mode, live_running, cam = False, False, "cam1_main"
    jpeg, frame_id, lock = None, 0, threading.Lock()
    cur = {"total": 0, "standing": 0, "stall_stand": 0, "active": 0, "eating": 0, "lying": 0, "cci": 0.0, "cci_state": "ok", "updated": "-"}
    daily = {"date": "", "samples": 0, "sum_tot": 0, "sum_st": 0, "sum_eat": 0, "sum_ly": 0, "sum_st_stall": 0, "sum_ly_stall": 0, "sum_cci": 0.0, "sum_cci_count": 0}
    stall_samples = 0
    ly_stall = 0
    empty_since = None
    heatmap_buffer: dict[str, list] = defaultdict(list)
    heatmap_archive: dict[str, list] = defaultdict(list)
    heatmap_date: str = ""
    last_heatmap_save: float = 0
    lame_tracker: dict[int, LamenessRecord] = {}  # cow_id -> record
    lame_buffer: dict[int, list] = defaultdict(list)  # cow_id -> [(hump, ts), ...]
    lame_crops: dict[int, bytes] = {}  # cow_id -> best crop JPEG
    lame_video_buffers: dict[int, list] = defaultdict(list)  # cow_id -> [jpeg_bytes]
    lame_last_save: float = 0
    lying_passage_counter: dict[str, int] = defaultdict(int)
    lying_passage_box: dict[str, tuple] = {}  # cam -> consecutive frames cow lying in passage
    alerts: dict[str, dict] = {}  # alert_id -> {ts, cam, msg, img_path, resolved}
    alert_next_id: int = 1

st = State()

def load_data():
    today = datetime.now().strftime("%Y-%m-%d")
    if os.path.exists(STATS_FILE):
        try:
            d = json.load(open(STATS_FILE))
            if d.get("date") == today:
                d.setdefault("sum_st_stall", 0)
                d.setdefault("sum_ly_stall", 0)
                d.setdefault("sum_cci", 0.0)
                d.setdefault("sum_cci_count", 0)
                st.daily = d
        except Exception: pass
    if st.daily.get("date") != today:
        st.daily = {"date": today, "samples": 0, "sum_tot": 0, "sum_st": 0, "sum_eat": 0, "sum_ly": 0}
    if os.path.exists(MILKING_FILE):
        try: st.milkings = json.load(open(MILKING_FILE))
        except Exception: pass
    if os.path.exists(HEATMAP_FILE):
        try:
            h = json.load(open(HEATMAP_FILE))
            if h.get("date") == today:
                st.heatmap_date = today
                for cam, pts in h.get("data", {}).items():
                    st.heatmap_archive[cam] = pts
        except Exception: pass
    if os.path.exists(LAME_FILE):
        try:
            lm = json.load(open(LAME_FILE))
            for r in lm:
                if r.get("resolved"): continue
                r.setdefault("clip_path", ""); r.setdefault("crop_path", "")
                st.lame_tracker[r["cow_id"]] = LamenessRecord(**r)
        except Exception: pass
    if os.path.exists(ALERTS_FILE):
        try:
            st.alerts = json.load(open(ALERTS_FILE))
            mids = [int(k) for k in st.alerts.keys() if k.isdigit()]
            if mids: st.alert_next_id = max(mids) + 1
        except Exception: pass

def save_data():
    try:
        json.dump(st.daily, open(STATS_FILE, "w"))
        json.dump(st.milkings[-20:], open(MILKING_FILE, "w"))
    except Exception: pass
    # heatmap aggregation every 30s
    now = time.time()
    if now - st.last_heatmap_save < 30:
        return
    st.last_heatmap_save = now
    try:
        for cam in CAMS:
            pts = st.heatmap_buffer.get(cam, [])
            if not pts: continue
            for cls_name in ["standing", "eating", "lying"]:
                filtered = [p for p in pts if p["cls"] == cls_name]
                if not filtered: continue
                avg_x = int(np.mean([p["x"] for p in filtered]))
                avg_y = int(np.mean([p["y"] for p in filtered]))
                st.heatmap_archive[cam].append({"cls": cls_name, "x": avg_x, "y": avg_y, "count": len(filtered), "ts": now})
            st.heatmap_buffer[cam].clear()
        # lameness evaluation every 60s
        if now - st.lame_last_save >= 60:
            st.lame_last_save = now
            cutoff = now - 86400 * LAME_ARCHIVE_DAYS
            lame_data = []
            for tid, samples in list(st.lame_buffer.items()):
                if len(samples) < 3:
                    continue
                humps = [h for h, _ in samples]
                avg_h = float(np.mean(humps))
                peak_h = float(np.max(humps))
                last_ts = samples[-1][1]
                if tid not in st.lame_tracker and avg_h > 5.0:
                    st.lame_tracker[tid] = LamenessRecord(cow_id=tid, cam="auto", first_detected=samples[0][1], last_seen=last_ts, avg_hump=avg_h, peak_hump=peak_h, samples=len(samples))
                    # write video clip
                    clip_name = f"lame_{tid}_{int(samples[0][1])}.mp4"
                    clip_path = os.path.join(LAME_VIDEO_DIR, clip_name)
                    if tid in st.lame_video_buffers and len(st.lame_video_buffers[tid]) > 10:
                        try:
                            frames_buf = st.lame_video_buffers[tid]
                            h4, w4 = len(frames_buf), 0
                            out = None
                            for fb in frames_buf:
                                img = cv2.imdecode(np.frombuffer(fb, np.uint8), cv2.IMREAD_COLOR)
                                if img is None: continue
                                if out is None:
                                    h4, w4 = img.shape[:2]
                                    out = cv2.VideoWriter(clip_path, cv2.VideoWriter_fourcc(*'mp4v'), 5.0, (w4, h4))
                                out.write(img)
                            if out: out.release()
                            if os.path.exists(clip_path) and os.path.getsize(clip_path) > 1000:
                                st.lame_tracker[tid].clip_path = clip_name
                        except Exception:
                            pass
                    if tid in st.lame_video_buffers:
                        del st.lame_video_buffers[tid]
                    # save crop image
                    if tid in st.lame_crops:
                        crop_name = f"lame_{tid}_{int(samples[0][1])}.jpg"
                        crop_path_f = os.path.join(LAME_VIDEO_DIR, crop_name)
                        with open(crop_path_f, "wb") as f:
                            f.write(st.lame_crops[tid])
                        st.lame_tracker[tid].crop_path = crop_name
                        del st.lame_crops[tid]
                elif tid in st.lame_tracker:
                    rec = st.lame_tracker[tid]
                    rec.last_seen = last_ts
                    rec.avg_hump = (rec.avg_hump * rec.samples + avg_h * len(humps)) / (rec.samples + len(humps))
                    rec.peak_hump = max(rec.peak_hump, peak_h)
                    rec.samples += len(humps)
                # build export data
                if tid in st.lame_tracker:
                    rec = st.lame_tracker[tid]
                    if now - rec.last_seen > 86400:
                        continue
                    lame_data.append({"cow_id": rec.cow_id, "cam": rec.cam, "first_detected": rec.first_detected, "last_seen": rec.last_seen, "avg_hump": round(rec.avg_hump, 1), "peak_hump": round(rec.peak_hump, 1), "samples": rec.samples, "clip_path": rec.clip_path, "crop_path": rec.crop_path, "resolved": rec.resolved})
            json.dump(lame_data, open(LAME_FILE, "w"))
            # save alerts
            json.dump(st.alerts, open(ALERTS_FILE, "w"))
        # prune old heatmap entries (>24h + cap at 5000 per cam)
        cutoff = now - 86400
        for cam in CAMS:
            pts = [p for p in st.heatmap_archive[cam] if p["ts"] > cutoff]
            if len(pts) > 5000:
                pts = pts[-5000:]
            st.heatmap_archive[cam] = pts
        # prune lame buffers (remove entries older than 10 min + cap total)
        old_cut = now - 600
        for tid in list(st.lame_buffer.keys()):
            if tid not in st.lame_tracker:
                if not st.lame_buffer[tid] or st.lame_buffer[tid][-1][1] < old_cut:
                    del st.lame_buffer[tid]
                    st.lame_video_buffers.pop(tid, None)
                    st.lame_crops.pop(tid, None)
        # prune old lame_tracker
        for tid in list(st.lame_tracker.keys()):
            if now - st.lame_tracker[tid].last_seen > 86400 * LAME_ARCHIVE_DAYS:
                del st.lame_tracker[tid]
        # cap lame video buffers total size to 50 MB
        total_vid = sum(len(v) for v in st.lame_video_buffers.values())
        if total_vid > 50_000_000:
            for tid in list(st.lame_video_buffers.keys()):
                if tid not in st.lame_tracker:
                    st.lame_video_buffers.pop(tid, None)
                    st.lame_crops.pop(tid, None)
                    if len(st.lame_video_buffers) < 10:
                        break
        # write to disk
        json.dump({"date": datetime.now().strftime("%Y-%m-%d"), "data": {cam: st.heatmap_archive[cam] for cam in CAMS}}, open(HEATMAP_FILE, "w"))
    except Exception:
        pass

load_data()

def open_cap(cam):
    cap = cv2.VideoCapture(f"rtsp://localhost:8554/{cam}", cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap

def analytics_loop():
    model = None
    while True:
        if st.training_mode:
            if model is not None:
                del model; model = None
                try: import torch; torch.cuda.empty_cache()
                except Exception: pass
            time.sleep(2); continue
        if model is None:
            model = YOLO(MODEL_PATH); model.fuse()
        st_c = eat_c = ly_c = 0
        st.stall_samples = 0
        st.ly_stall = 0
        for c in CAMS:
            if st.training_mode: break
            cap = open_cap(c)
            ret, frame = cap.read(); cap.release()
            if not ret or frame is None: continue
            res = model.predict(frame, conf=0.4, imgsz=1024, verbose=False)[0]
            has_k = res.keypoints is not None and len(res.keypoints) > 0
            k_xy = res.keypoints.xy.cpu().numpy() if has_k else []
            k_cf = res.keypoints.conf.cpu().numpy() if (has_k and res.keypoints.conf is not None) else None
            if res.boxes is not None:
                xyxy = res.boxes.xyxy.cpu().numpy().astype(int) if hasattr(res.boxes, 'xyxy') else None
                confs = res.boxes.conf.cpu().numpy() if hasattr(res.boxes, 'conf') else None
                for i, cid in enumerate(res.boxes.cls.cpu().numpy().astype(int)):
                    if confs is not None and i < len(confs) and confs[i] < 0.5:
                        continue
                    cn = model.names.get(cid, "")
                    if cn == "cow_standing":
                        st_c += 1
                        if xyxy is not None and i < len(xyxy):
                            b = xyxy[i]; cx_z = (b[0] + b[2]) // 2; cy_z = (b[1] + b[3]) // 2
                            try:
                                hf, wf = frame.shape[:2]
                                if get_zone_type(c, cx_z, cy_z, wf, hf) == 0:
                                    st.stall_samples += 1
                            except:
                                pass
                    elif cn == "cow_eating": eat_c += 1
                    elif cn == "cow_lying":
                        ly_c += 1
                        st.ly_stall += 1
                        # Check if this lying cow is BELOW the zone line (in passage)
                        if xyxy is not None and i < len(xyxy):
                            b = xyxy[i]; cx_z = (b[0] + b[2]) // 2; cy_z = (b[1] + b[3]) // 2
                            try:
                                hf, wf = frame.shape[:2]
                                # For lying cows, check top edge of bbox (y1), not center
                                check_y = b[1]  # top of bbox
                                if get_zone_type(c, (b[0]+b[2])//2, check_y, wf, hf) == 1:  # below line = activity
                                    st.lying_passage_counter[c] += 1
                                    st.lying_passage_box[c] = b  # save bbox
                                else:
                                    st.lying_passage_counter[c] = 0
                                if st.lying_passage_counter[c] >= 5:
                                        st.lying_passage_counter[c] = 0  # reset
                                        dup = False
                                        for a in st.alerts.values():
                                            if not a.get("resolved") and a.get("cam") == c and a.get("msg") == "Лежит в проходе" and time.time() - a.get("ts", 0) < 3600:
                                                dup = True; break
                                        if not dup:
                                            alert_key = f"lying_in_passage_{int(time.time())}"
                                            img_name = f"{alert_key}.jpg"
                                            img_path = os.path.join(ALERT_IMG_DIR, img_name)
                                            # draw red bbox on saved frame
                                            frame_copy = frame.copy()
                                            bb = st.lying_passage_box.get(c)
                                            if bb:
                                                cv2.rectangle(frame_copy, (bb[0],bb[1]), (bb[2],bb[3]), (0,0,255), 3)
                                                cv2.putText(frame_copy, "⚠ В ПРОХОДЕ", (bb[0], bb[1]-10), 0, 0.7, (0,0,255), 2)
                                            cv2.imwrite(img_path, frame_copy, [cv2.IMWRITE_JPEG_QUALITY, 85])
                                            st.alerts[str(st.alert_next_id)] = {
                                                "id": st.alert_next_id, "ts": time.time(),
                                                "cam": c, "msg": "Лежит в проходе",
                                                "img": img_name, "resolved": False
                                            }
                                            st.alert_next_id += 1
                            except:
                                pass
                    if xyxy is not None and i < len(xyxy):
                        b = xyxy[i]; cx = (b[0] + b[2]) // 2; cy = (b[1] + b[3]) // 2
                        st.heatmap_buffer[c].append({"x": cx, "y": cy, "cls": cn.replace("cow_", ""), "ts": time.time()})
                    # Lameness detection: standing cow + side view + keypoints available
                    if cn == "cow_standing" and has_k and i < len(k_xy):
                        ky = k_xy[i]
                        kc = k_cf[i] if k_cf is not None and i < len(k_cf) else None
                        if is_side_view(ky, b):
                            hi = compute_hump_index(ky, kc)
                            if hi is not None:
                                fake_id = int(time.time() * 100) % 100000 + i
                                st.lame_buffer[fake_id].append((hi, time.time()))
                                if len(st.lame_buffer[fake_id]) > 50:
                                    st.lame_buffer[fake_id].pop(0)
                                # save best crop (with +30px padding)
                                if fake_id not in st.lame_crops or hi > max([h for h, _ in st.lame_buffer[fake_id][:-1]], default=0):
                                    x1, y1, x2, y2 = max(0, b[0]-30), max(0, b[1]-30), min(frame.shape[1], b[2]+30), min(frame.shape[0], b[3]+30)
                                    crop = frame[y1:y2, x1:x2]
                                    if crop.size > 0:
                                        _, buf_crop = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
                                        st.lame_crops[fake_id] = buf_crop.tobytes()
                                if len(st.lame_video_buffers[fake_id]) < 150:
                                    _, buf_jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 72])
                                    st.lame_video_buffers[fake_id].append(buf_jpg.tobytes())
        tot = st_c + eat_c + ly_c
        if not st.training_mode:
            now_ts = time.time()
            today = datetime.now().strftime("%Y-%m-%d")
            if st.daily["date"] != today:
                st.daily = {"date": today, "samples": 0, "sum_tot": 0, "sum_st": 0, "sum_eat": 0, "sum_ly": 0, "sum_st_stall": 0, "sum_ly_stall": 0, "sum_cci": 0.0, "sum_cci_count": 0}
            if tot <= 3:
                if st.empty_since is None: st.empty_since = now_ts
            else:
                if st.empty_since is not None:
                    dur_min = round((now_ts - st.empty_since) / 60, 1)
                    if dur_min >= 5.0:
                        st.milkings.append({"start": datetime.fromtimestamp(st.empty_since).strftime("%H:%M"), "end": datetime.now().strftime("%H:%M"), "dur": dur_min, "ts": now_ts})
                    st.empty_since = None
                st.daily["samples"] += 1
                st.daily["sum_tot"] += tot; st.daily["sum_st"] += st_c; st.daily["sum_st_stall"] += st.stall_samples
                st.daily["sum_eat"] += eat_c; st.daily["sum_ly"] += ly_c; st.daily["sum_ly_stall"] += st.ly_stall
            st.milkings = [m for m in st.milkings if now_ts - m["ts"] <= 86400]
            save_data()
            # CCI: only in window 60-150 min after last milking
            stall_cows = st.stall_samples + st.ly_stall
            cci, cci_state = 0.0, "no_data"
            in_window = False
            for m in sorted(st.milkings, key=lambda x: x["ts"], reverse=True):
                mins_since = (now_ts - m["ts"]) / 60
                if mins_since < 60:
                    cci_state = f"ждём 60 мин после дойки ({int(mins_since)}/{60})"
                    break
                elif mins_since <= 150:
                    in_window = True
                    cci = round((st.ly_stall / max(1, stall_cows)) * 100, 1) if stall_cows > 0 else 0.0
                    cci_state = f"окно {int(mins_since)}/150 мин"
                    # accumulate for daily average
                    if stall_cows > 0:
                        st.daily["sum_cci"] += cci
                        st.daily["sum_cci_count"] += 1
                    break
                else:
                    cci_state = "вне окна (>150 мин после дойки)"
            if not st.milkings:
                cci_state = "нет данных о дойках"
            st.cur = {"total": tot, "standing": st_c, "stall_stand": st.stall_samples, "active": st_c - st.stall_samples, "eating": eat_c, "lying": ly_c, "cci": cci, "cci_state": cci_state, "updated": datetime.now().strftime("%H:%M:%S")}
        time.sleep(5)

def live_worker():
    model = YOLO(MODEL_PATH); model.fuse()
    cap = open_cap(st.cam)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cur_cam = st.cam
    starts, prev = {}, time.time()
    while st.live_running and not st.training_mode:
        if st.cam != cur_cam:
            cur_cam = st.cam; cap.release(); cap = open_cap(cur_cam); cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ret, frame = cap.read()
        if not ret or frame is None:
            cap.release(); time.sleep(0.5); cap = open_cap(cur_cam); cap.set(cv2.CAP_PROP_BUFFERSIZE, 1); continue
        now = time.time(); fps = 1.0 / max(1e-5, now - prev); prev = now
        res = model.track(frame, iou=0.4, conf=0.4, persist=True, imgsz=1024, verbose=False, tracker="/home/sergey/cowdetector/cow_detector_ai/bytetrack_cow.yaml")[0]
        h, w = frame.shape[:2]; panel = np.full((h, 300, 3), 36, dtype=np.uint8)
        cv2.putText(panel, f"LIVE: {cur_cam.upper()}", (10, 30), 0, 0.55, (78,168,222), 2)
        y_pos, cnt = 70, {"cow_standing":0, "cow_eating":0, "cow_lying":0}
        if res.boxes is not None and res.boxes.id is not None:
            boxes = res.boxes.xyxy.cpu().numpy().astype(int)
            ids = res.boxes.id.cpu().numpy().astype(int)
            clss = res.boxes.cls.cpu().numpy().astype(int)
            has_k = res.keypoints is not None and len(res.keypoints) > 0
            k_xy = res.keypoints.xy.cpu().numpy() if has_k else []
            k_cf = res.keypoints.conf.cpu().numpy() if (has_k and res.keypoints.conf is not None) else None
            for i, (b, tid, cid) in enumerate(zip(boxes, ids, clss)):
                cname = model.names.get(cid, "")
                cx = (b[0] + b[2]) // 2
                cy = (b[1] + b[3]) // 2
                st.heatmap_buffer[cur_cam].append({"x": cx, "y": cy, "cls": cname.replace("cow_", ""), "ts": now})
                if len(st.heatmap_buffer[cur_cam]) > 500:
                    st.heatmap_buffer[cur_cam].pop(0)
                if cname in cnt: cnt[cname] += 1
                # Colors: lying=green, standing in stall=orange, standing active=red, eating=blue
                if cname == "cow_lying":
                    col = (0, 200, 0)
                elif cname == "cow_eating":
                    col = (255, 100, 0)
                elif cname == "cow_standing":
                    try:
                        cx_z = (b[0] + b[2]) // 2; cy_z = (b[1] + b[3]) // 2
                        if get_zone_type(cur_cam, cx_z, cy_z, w, h) == 0:
                            col = (0, 130, 255)  # orange - stall
                        else:
                            col = (0, 0, 255)  # red - active
                    except:
                        col = (0, 0, 255)
                else:
                    col = (100, 100, 100)
                if tid not in starts: starts[tid] = now
                t_str = f"{int((now-starts[tid])//60):02d}:{int((now-starts[tid])%60):02d}"
                cv2.rectangle(frame, (b[0],b[1]), (b[2],b[3]), col, 2)
                cv2.putText(frame, f"#{tid} {cname.replace('cow_','')} {t_str}", (b[0], max(15,b[1]-5)), 0, 0.5, col, 2)
                if has_k and i < len(k_xy):
                    pts = k_xy[i]
                    for a, b_idx in EDGES:
                        if a < len(pts) and b_idx < len(pts):
                            p1, p2 = (int(pts[a][0]), int(pts[a][1])), (int(pts[b_idx][0]), int(pts[b_idx][1]))
                            if p1[0]>0 and p1[1]>0 and p2[0]>0 and p2[1]>0 and (k_cf is None or (k_cf[i][a]>=0.35 and k_cf[i][b_idx]>=0.35)):
                                cv2.line(frame, p1, p2, (255,200,0), 2)
                    for idx, (kx, ky) in enumerate(pts):
                        if kx>0 and ky>0 and (k_cf is None or k_cf[i][idx]>=0.35): cv2.circle(frame, (int(kx),int(ky)), 4, COLORS[idx%7], -1)
                if y_pos < h - 75: cv2.putText(panel, f"{tid:3d} {cname.replace('cow_','')[:5]:5s} {t_str}", (10, y_pos), 0, 0.5, col, 1); y_pos += 24
        cv2.putText(panel, f"St:{cnt['cow_standing']} Eat:{cnt['cow_eating']} Ly:{cnt['cow_lying']}", (10, h-45), 0, 0.5, (255,255,255), 1)
        cv2.putText(panel, f"FPS: {fps:.1f} | Click -> Next", (10, h-18), 0, 0.42, (100,255,100), 1)
        ok, buf = cv2.imencode(".jpg", np.hstack((frame, panel)), [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            with st.lock: st.jpeg, st.frame_id = buf.tobytes(), st.frame_id + 1
    cap.release(); del model
    try: import torch; torch.cuda.empty_cache()
    except Exception: pass
    with st.lock: st.jpeg = None

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def cors(self): self.send_header("Access-Control-Allow-Origin", "*"); self.send_header("Cache-Control", "no-store")
    def do_GET(self):
        p = urlparse(self.path); qs = parse_qs(p.query); cam = qs.get("cam", ["cam1_main"])[0]
        if p.path == "/start":
            st.training_mode = False
            if st.live_running: st.cam = cam
            else: st.cam, st.live_running = cam, True; threading.Thread(target=live_worker, daemon=True).start()
            self.send_response(200); self.cors(); self.end_headers()
        elif p.path == "/stop": st.live_running = False; self.send_response(200); self.cors(); self.end_headers()
        elif p.path == "/training":
            mode = qs.get("enable", ["1"])[0] == "1"
            st.training_mode = mode
            if mode: st.live_running = False
            self.send_response(200); self.cors(); self.end_headers()
        elif p.path == "/stats":
            s = max(1, st.daily["samples"])
            avg_ly = st.daily["sum_ly_stall"] / s if s > 0 else 0
            avg_st = st.daily["sum_st_stall"] / s if s > 0 else 0
            avg_st_all = st.daily["sum_st"] / s if s > 0 else 0
            daily_stall_denom = avg_ly + avg_st
            avg_cci = round((avg_ly / max(1, daily_stall_denom)) * 100, 1) if daily_stall_denom > 0 else 0.0
            # CCI average over window samples
            win_cci = round(st.daily["sum_cci"] / max(1, st.daily["sum_cci_count"]), 1) if st.daily["sum_cci_count"] > 0 else 0.0
            avg_tot = st.daily["sum_tot"]/s if s > 0 else 1
            hours_total = 24.0
            hours_lying = round(hours_total * (avg_ly / avg_tot) if avg_tot > 0 else 0, 1)
            hours_standing = round(hours_total * (avg_st / avg_tot) if avg_tot > 0 else 0, 1)
            hours_eating = round(hours_total * (st.daily["sum_eat"]/s / avg_tot) if avg_tot > 0 else 0, 1)
            avg = {"total": round(avg_tot, 1), "standing": round(avg_st_all, 1), "eating": round(st.daily["sum_eat"]/s, 1), "lying": round(st.daily["sum_ly"]/s, 1), "cci": avg_cci, "hours_lying": hours_lying, "hours_standing": hours_standing, "hours_eating": hours_eating, "stall_pct": round(st.daily["sum_st_stall"] / max(1, st.daily["sum_st"]) * 100, 1), "win_cci": win_cci, "win_samples": st.daily["sum_cci_count"]}
            cur_m = round((time.time() - st.empty_since)/60, 1) if st.empty_since else 0
            self.send_response(200); self.cors(); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps({"training_mode": st.training_mode, "live": st.live_running, "cur": st.cur, "avg": avg, "milkings": st.milkings, "cur_milking_min": cur_m}).encode())
        elif p.path == "/lameness":
            lame_list = []
            for rec in st.lame_tracker.values():
                if time.time() - rec.last_seen > 86400:
                    continue
                lame_list.append({"cow_id": rec.cow_id, "cam": rec.cam, "first_detected": datetime.fromtimestamp(rec.first_detected).strftime("%m-%d %H:%M"), "last_seen": datetime.fromtimestamp(rec.last_seen).strftime("%m-%d %H:%M"), "avg_hump": round(rec.avg_hump, 1), "peak_hump": round(rec.peak_hump, 1), "samples": rec.samples, "has_clip": bool(rec.clip_path)})
            lame_list.sort(key=lambda x: x["peak_hump"], reverse=True)
            self.send_response(200); self.cors(); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps({"count": len(lame_list), "cows": lame_list}).encode())
        elif p.path == "/lame_video":
            cid = qs.get("id", [None])[0]
            if cid:
                try: cid = int(cid)
                except: cid = None
            clip_path = None
            if cid and cid in st.lame_tracker:
                clip_path = st.lame_tracker[cid].clip_path
            if clip_path and os.path.exists(os.path.join(LAME_VIDEO_DIR, clip_path)):
                with open(os.path.join(LAME_VIDEO_DIR, clip_path), "rb") as f:
                    video = f.read()
                self.send_response(200); self.send_header("Content-Type", "video/mp4"); self.send_header("Cache-Control", "max-age=3600"); self.end_headers()
                self.wfile.write(video)
            else:
                self.send_response(404); self.end_headers()
        elif p.path == "/lame_crop":
            cid = qs.get("id", [None])[0]
            if cid:
                try: cid = int(cid)
                except: cid = None
            crop_path = None
            if cid and cid in st.lame_tracker:
                crop_path = st.lame_tracker[cid].crop_path
            if crop_path and os.path.exists(os.path.join(LAME_VIDEO_DIR, crop_path)):
                with open(os.path.join(LAME_VIDEO_DIR, crop_path), "rb") as f:
                    crop = f.read()
                self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.send_header("Cache-Control", "max-age=3600"); self.end_headers()
                self.wfile.write(crop)
            else:
                self.send_response(404); self.end_headers()
        elif p.path == "/alerts":
            self.send_response(200); self.cors(); self.send_header("Content-Type", "application/json"); self.end_headers()
            sorted_alerts = sorted(st.alerts.values(), key=lambda x: x.get("ts", 0), reverse=True)
            self.wfile.write(json.dumps({"count": len(sorted_alerts), "alerts": sorted_alerts}).encode())
        elif p.path == "/resolve_alert":
            try: aid = str(int(qs.get("id", [0])[0]))
            except: aid = None
            if aid and aid in st.alerts:
                st.alerts[aid]["resolved"] = True
                json.dump(st.alerts, open(ALERTS_FILE, "w"))
                self.send_response(200); self.cors(); self.end_headers()
            else:
                self.send_response(400); self.end_headers()
        elif p.path == "/alert_img":
            img = qs.get("img", [None])[0]
            if img and os.path.exists(os.path.join(ALERT_IMG_DIR, img)):
                with open(os.path.join(ALERT_IMG_DIR, img), "rb") as f:
                    self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.end_headers()
                    self.wfile.write(f.read())
            else:
                self.send_response(404); self.end_headers()
        elif p.path == "/zone_config":
            cam = qs.get("cam", [None])[0]
            if cam and cam in zones_config:
                self.send_response(200); self.cors(); self.send_header("Content-Type", "application/json"); self.end_headers()
                self.wfile.write(json.dumps({"cam": cam, "line": zones_config[cam].get("line", []), "labels": ZONE_LABELS}).encode())
            else:
                self.send_response(400); self.end_headers()
        elif p.path == "/zone_frame":
            cam = qs.get("cam", [None])[0]
            if cam and cam in zones_config:
                cap = open_cap(cam)
                ret, frame = cap.read(); cap.release()
                if ret and frame is not None:
                    line = zones_config[cam].get("line", [])
                    if len(line) >= 4:
                        h, w = frame.shape[:2]
                        p1 = (int(line[0]*w), int(line[1]*h))
                        p2 = (int(line[2]*w), int(line[3]*h))
                        cv2.line(frame, p1, p2, (0, 255, 0), 3)
                    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if ok:
                        self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.send_header("Cache-Control", "no-store"); self.end_headers()
                        self.wfile.write(buf.tobytes())
                    else:
                        self.send_response(500); self.end_headers()
                else:
                    self.send_response(500); self.end_headers()
            else:
                self.send_response(400); self.end_headers()
        elif p.path == "/heatmap":
            filter_cam = qs.get("cam", [None])[0]
            summary = qs.get("summary", ["0"])[0] == "1"
            now = time.time()
            cutoff = now - 86400
            if summary:
                # global totals across all cameras
                global_totals = {"standing": 0, "eating": 0, "lying": 0}
                cam_totals = {}
                for cam in CAMS:
                    if filter_cam and cam != filter_cam: continue
                    pts = [p for p in st.heatmap_archive.get(cam, []) if p["ts"] > cutoff]
                    if not pts: continue
                    ct = {"standing": 0, "eating": 0, "lying": 0}
                    for p in pts:
                        c = p["cls"]
                        if c in ct: ct[c] += p["count"]; global_totals[c] += p["count"]
                    cam_totals[cam] = ct
                grand = sum(global_totals.values()) or 1
                data = {}
                for cam, ct in cam_totals.items():
                    data[cam] = {k: {"total": v, "pct": round(v / grand * 100, 1)} for k, v in ct.items()}
                data["_section"] = {k: {"total": v, "pct": round(v / grand * 100, 1)} for k, v in global_totals.items()}
            else:
                data = {}
                for cam in CAMS:
                    if filter_cam and cam != filter_cam: continue
                    pts = [p for p in st.heatmap_archive.get(cam, []) if p["ts"] > cutoff]
                    if pts: data[cam] = pts
                else:
                    data[cam] = pts
            self.send_response(200); self.cors(); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps(data).encode())
        elif p.path == "/logo":
            try:
                with open("/home/sergey/cowdetector/stream/logo.jpg", "rb") as f:
                    logo = f.read()
                self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.send_header("Cache-Control", "max-age=86400"); self.end_headers()
                self.wfile.write(logo)
            except Exception:
                self.send_response(404); self.end_headers()
        elif p.path == "/video_feed":
            self.send_response(200); self.cors(); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME"); self.end_headers()
            last = -1
            try:
                while st.live_running and not st.training_mode:
                    with st.lock: fid, jpg = st.frame_id, st.jpeg
                    if jpg and fid != last: last = fid; self.wfile.write(b"--FRAME\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(0.03)
            except Exception: pass

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_POST(self):
        p = urlparse(self.path)
        if p.path == "/save_zones":
            try:
                length = int(self.headers.get('Content-Length', 0))
                body = self.rfile.read(length)
                data = json.loads(body)
                cam = data.get("cam")
                line = data.get("line")
                if cam and cam in zones_config and line and len(line) == 4:
                    zones_config[cam] = {"line": line}
                    json.dump(zones_config, open(ZONES_FILE, "w"))
                    self.send_response(200); self.cors(); self.end_headers()
                else:
                    self.send_response(400); self.end_headers()
            except Exception:
                self.send_response(400); self.end_headers()

if __name__ == "__main__":
    threading.Thread(target=analytics_loop, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", 8890), Handler).serve_forever()