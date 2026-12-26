import os, cv2, time, json, threading, numpy as np
from collections import defaultdict
from datetime import datetime
from ultralytics import YOLO
from .config import *
from .tracker import get_zone_type
from .lameness import compute_hump_index, is_side_view, LamenessRecord

def analytics_loop(st):
    model = None
    while True:
        if st.training_mode:
            if model is not None:
                del model; model = None; st.model = None
                try: import torch; torch.cuda.empty_cache()
                except: pass
            time.sleep(2); continue
        if model is None:
            model = YOLO(MODEL_PATH); model.fuse(); st.model = model
        st_c = eat_c = ly_c = 0
        st.stall_samples = 0
        st.ly_stall = 0
        for c in CAMS:
            if st.training_mode: break
            cap = cv2.VideoCapture(f"rtsp://localhost:8554/{c}", cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ret, frame = cap.read(); cap.release()
            if not ret or frame is None: continue
            with st.model_lock:
                st.model_busy = True
                res = model.predict(frame, conf=0.4, imgsz=1024, verbose=False)[0]
                st.model_busy = False
            has_k = res.keypoints is not None and len(res.keypoints) > 0
            k_xy = res.keypoints.xy.cpu().numpy() if has_k else []
            k_cf = res.keypoints.conf.cpu().numpy() if (has_k and res.keypoints.conf is not None) else None
            if res.boxes is not None:
                xyxy = res.boxes.xyxy.cpu().numpy().astype(int) if hasattr(res.boxes, 'xyxy') else None
                confs = res.boxes.conf.cpu().numpy() if hasattr(res.boxes, 'conf') else None
                for i, cid in enumerate(res.boxes.cls.cpu().numpy().astype(int)):
                    if confs is not None and i < len(confs) and confs[i] < 0.5: continue
                    cn = model.names.get(cid, "")
                    if cn == "cow_standing":
                        st_c += 1
                        if xyxy is not None and i < len(xyxy):
                            b = xyxy[i]; cx_z = (b[0] + b[2]) // 2; cy_z = (b[1] + b[3]) // 2
                            try:
                                hf, wf = frame.shape[:2]
                                if get_zone_type(c, cx_z, cy_z, wf, hf) == 0: st.stall_samples += 1
                            except: pass
                    elif cn == "cow_eating": eat_c += 1
                    elif cn == "cow_lying":
                        ly_c += 1
                        st.ly_stall += 1
                        if xyxy is not None and i < len(xyxy):
                            b = xyxy[i]; cx_z = (b[0] + b[2]) // 2; cy_z = (b[1] + b[3]) // 2
                            try:
                                hf, wf = frame.shape[:2]
                                if get_zone_type(c, (b[0]+b[2])//2, b[1], wf, hf) == 1:
                                    st.lying_passage_counter[c] += 1
                                    st.lying_passage_box[c] = b
                                else:
                                    st.lying_passage_counter[c] = 0
                                if st.lying_passage_counter[c] >= 5:
                                    st.lying_passage_counter[c] = 0
                                    dup = any(not a.get("resolved") and a.get("cam") == c and a.get("msg") == "Лежит в проходе" and time.time() - a.get("ts", 0) < 3600 for a in st.alerts.values())
                                    if not dup:
                                        ak = f"lying_in_passage_{int(time.time())}"
                                        img_n = f"{ak}.jpg"
                                        img_p = os.path.join(ALERT_IMG_DIR, img_n)
                                        fc = frame.copy()
                                        bb = st.lying_passage_box.get(c)
                                        if bb:
                                            cv2.rectangle(fc, (bb[0],bb[1]), (bb[2],bb[3]), (0,0,255), 3)
                                            cv2.putText(fc, "⚠ В ПРОХОДЕ", (bb[0], bb[1]-10), 0, 0.7, (0,0,255), 2)
                                        cv2.imwrite(img_p, fc, [cv2.IMWRITE_JPEG_QUALITY, 85])
                                        st.alerts[str(st.alert_next_id)] = {"id": st.alert_next_id, "ts": time.time(), "cam": c, "msg": "Лежит в проходе", "img": img_n, "resolved": False}
                                        st.alert_next_id += 1
                            except: pass
                    if xyxy is not None and i < len(xyxy):
                        b = xyxy[i]; cx = (b[0] + b[2]) // 2; cy = (b[1] + b[3]) // 2
                        st.heatmap_buffer[c].append({"x": cx, "y": cy, "cls": cn.replace("cow_", ""), "ts": time.time()})
                    if cn == "cow_standing" and has_k and i < len(k_xy):
                        ky = k_xy[i]; kc = k_cf[i] if k_cf is not None and i < len(k_cf) else None
                        if is_side_view(ky, b):
                            hi = compute_hump_index(ky, kc)
                            if hi is not None:
                                fid = int(time.time() * 100) % 100000 + i
                                st.lame_buffer[fid].append((hi, time.time()))
                                if len(st.lame_buffer[fid]) > 50: st.lame_buffer[fid].pop(0)
                                if fid not in st.lame_crops or hi > max([h for h, _ in st.lame_buffer[fid][:-1]], default=0):
                                    c1, c2 = max(0, b[0]-30), max(0, b[1]-30); c3, c4 = min(frame.shape[1], b[2]+30), min(frame.shape[0], b[3]+30)
                                    crop = frame[c2:c4, c1:c3]
                                    if crop.size > 0: _, bc = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85]); st.lame_crops[fid] = bc.tobytes()
                                if len(st.lame_video_buffers[fid]) < 150:
                                    _, bj = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 72]); st.lame_video_buffers[fid].append(bj.tobytes())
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
            try: _save_data(st, now_ts)
            except: pass
            stall_cows = st.stall_samples + st.ly_stall
            cci, cci_state = 0.0, "no_data"
            for m in sorted(st.milkings, key=lambda x: x["ts"], reverse=True):
                mins_since = (now_ts - m["ts"]) / 60
                if mins_since < 60: cci_state = f"ждём 60 мин после дойки ({int(mins_since)}/{60})"; break
                elif mins_since <= 150:
                    cci = round((st.ly_stall / max(1, stall_cows)) * 100, 1) if stall_cows > 0 else 0.0
                    cci_state = f"окно {int(mins_since)}/150 мин"
                    if stall_cows > 0: st.daily["sum_cci"] += cci; st.daily["sum_cci_count"] += 1
                    break
                else: cci_state = "вне окна (>150 мин после дойки)"
            if not st.milkings: cci_state = "нет данных о дойках"
            st.cur = {"total": tot, "standing": st_c, "stall_stand": st.stall_samples, "active": st_c - st.stall_samples, "eating": eat_c, "lying": ly_c, "cci": cci, "cci_state": cci_state, "updated": datetime.now().strftime("%H:%M:%S")}
        time.sleep(5)

def _save_data(st, now):
    try:
        json.dump(st.daily, open(STATS_FILE, "w"))
        json.dump(st.milkings[-20:], open(MILKING_FILE, "w"))
    except: pass
    if now - st.last_heatmap_save < 30: return
    st.last_heatmap_save = now
    try:
        for cam in CAMS:
            pts = st.heatmap_buffer.get(cam, [])
            if not pts: continue
            for cls_name in ["standing", "eating", "lying"]:
                flt = [p for p in pts if p["cls"] == cls_name]
                if not flt: continue
                st.heatmap_archive[cam].append({"cls": cls_name, "x": int(np.mean([p["x"] for p in flt])), "y": int(np.mean([p["y"] for p in flt])), "count": len(flt), "ts": now})
            st.heatmap_buffer[cam].clear()
        if now - st.lame_last_save >= 60:
            st.lame_last_save = now
            lame_data = []
            for tid, samples in list(st.lame_buffer.items()):
                if len(samples) < 3: continue
                humps = [h for h, _ in samples]
                avg_h, peak_h, last_ts = float(np.mean(humps)), float(np.max(humps)), samples[-1][1]
                if tid not in st.lame_tracker and avg_h > 5.0:
                    st.lame_tracker[tid] = LamenessRecord(cow_id=tid, cam="auto", first_detected=samples[0][1], last_seen=last_ts, avg_hump=avg_h, peak_hump=peak_h, samples=len(samples))
                    clip_name = f"lame_{tid}_{int(samples[0][1])}.mp4"
                    clip_path = os.path.join(LAME_VIDEO_DIR, clip_name)
                    if tid in st.lame_video_buffers and len(st.lame_video_buffers[tid]) > 10:
                        try:
                            frames_buf = st.lame_video_buffers[tid]; out = None
                            for fb in frames_buf:
                                img = cv2.imdecode(np.frombuffer(fb, np.uint8), cv2.IMREAD_COLOR)
                                if img is None: continue
                                if out is None: h4, w4 = img.shape[:2]; out = cv2.VideoWriter(clip_path, cv2.VideoWriter_fourcc(*'mp4v'), 5.0, (w4, h4))
                                out.write(img)
                            if out: out.release()
                            if os.path.exists(clip_path) and os.path.getsize(clip_path) > 1000: st.lame_tracker[tid].clip_path = clip_name
                        except: pass
                    if tid in st.lame_video_buffers: del st.lame_video_buffers[tid]
                    if tid in st.lame_crops:
                        crop_name = f"lame_{tid}_{int(samples[0][1])}.jpg"
                        crop_path_f = os.path.join(LAME_VIDEO_DIR, crop_name)
                        with open(crop_path_f, "wb") as f: f.write(st.lame_crops[tid])
                        st.lame_tracker[tid].crop_path = crop_name
                        del st.lame_crops[tid]
                elif tid in st.lame_tracker:
                    rec = st.lame_tracker[tid]
                    rec.last_seen = last_ts
                    rec.avg_hump = (rec.avg_hump * rec.samples + avg_h * len(humps)) / (rec.samples + len(humps))
                    rec.peak_hump = max(rec.peak_hump, peak_h); rec.samples += len(humps)
                if tid in st.lame_tracker:
                    rec = st.lame_tracker[tid]
                    if now - rec.last_seen > 86400: continue
                    lame_data.append({"cow_id": rec.cow_id, "cam": rec.cam, "first_detected": rec.first_detected, "last_seen": rec.last_seen, "avg_hump": round(rec.avg_hump, 1), "peak_hump": round(rec.peak_hump, 1), "samples": rec.samples, "clip_path": rec.clip_path, "crop_path": rec.crop_path, "resolved": rec.resolved})
            json.dump(lame_data, open(LAME_FILE, "w"))
            json.dump(st.alerts, open(ALERTS_FILE, "w"))
        cutoff = now - 86400
        for cam in CAMS:
            pts = [p for p in st.heatmap_archive[cam] if p["ts"] > cutoff]
            if len(pts) > 5000: pts = pts[-5000:]
            st.heatmap_archive[cam] = pts
        oc = now - 600
        for tid in list(st.lame_buffer.keys()):
            if tid not in st.lame_tracker:
                if not st.lame_buffer[tid] or st.lame_buffer[tid][-1][1] < oc:
                    del st.lame_buffer[tid]; st.lame_video_buffers.pop(tid, None); st.lame_crops.pop(tid, None)
        for tid in list(st.lame_tracker.keys()):
            if now - st.lame_tracker[tid].last_seen > 86400 * LAME_ARCHIVE_DAYS: del st.lame_tracker[tid]
        tv = sum(len(v) for v in st.lame_video_buffers.values())
        if tv > 50_000_000:
            for tid in list(st.lame_video_buffers.keys()):
                if tid not in st.lame_tracker:
                    st.lame_video_buffers.pop(tid, None); st.lame_crops.pop(tid, None)
                    if len(st.lame_video_buffers) < 10: break
        json.dump({"date": datetime.now().strftime("%Y-%m-%d"), "data": {cam: st.heatmap_archive[cam] for cam in CAMS}}, open(HEATMAP_FILE, "w"))
    except: pass