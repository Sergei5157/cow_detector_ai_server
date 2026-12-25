import os, cv2, time, numpy as np
from ultralytics import YOLO
from .config import CAMS, EDGES, COLORS, MODEL_PATH
from .tracker import get_zone_type

def open_cap(cam):
    cap = cv2.VideoCapture(f"rtsp://localhost:8554/{cam}", cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap

def live_worker(st):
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
                cx = (b[0] + b[2]) // 2; cy = (b[1] + b[3]) // 2
                st.heatmap_buffer[cur_cam].append({"x": cx, "y": cy, "cls": cname.replace("cow_", ""), "ts": now})
                if len(st.heatmap_buffer[cur_cam]) > 500: st.heatmap_buffer[cur_cam].pop(0)
                if cname in cnt: cnt[cname] += 1
                if cname == "cow_lying": col = (0, 200, 0)
                elif cname == "cow_eating": col = (255, 100, 0)
                elif cname == "cow_standing":
                    try: zt = get_zone_type(cur_cam, cx, cy, w, h); col = (0, 130, 255) if zt == 0 else (0, 0, 255)
                    except: col = (0, 0, 255)
                else: col = (100, 100, 100)
                if tid not in starts: starts[tid] = now
                ts_str = f"{int((now-starts[tid])//60):02d}:{int((now-starts[tid])%60):02d}"
                cv2.rectangle(frame, (b[0],b[1]), (b[2],b[3]), col, 2)
                cv2.putText(frame, f"#{tid} {cname.replace('cow_','')} {ts_str}", (b[0], max(15,b[1]-5)), 0, 0.5, col, 2)
                if has_k and i < len(k_xy):
                    pts = k_xy[i]
                    for a, bi in [(0,1),(1,2),(2,3),(3,4),(4,5),(3,6)]:
                        if a < len(pts) and bi < len(pts):
                            p1, p2 = (int(pts[a][0]), int(pts[a][1])), (int(pts[bi][0]), int(pts[bi][1]))
                            if p1[0]>0 and p1[1]>0 and p2[0]>0 and p2[1]>0 and (k_cf is None or (k_cf[i][a]>=0.35 and k_cf[i][bi]>=0.35)):
                                cv2.line(frame, p1, p2, (255,200,0), 2)
                    for idx, (kx, ky) in enumerate(pts):
                        if kx>0 and ky>0 and (k_cf is None or k_cf[i][idx]>=0.35): cv2.circle(frame, (int(kx),int(ky)), 4, COLORS[idx%7], -1)
                if y_pos < h - 75: cv2.putText(panel, f"{tid:3d} {cname.replace('cow_','')[:5]:5s} {ts_str}", (10, y_pos), 0, 0.5, col, 1); y_pos += 24
        cv2.putText(panel, f"St:{cnt['cow_standing']} Eat:{cnt['cow_eating']} Ly:{cnt['cow_lying']}", (10, h-45), 0, 0.5, (255,255,255), 1)
        cv2.putText(panel, f"FPS: {fps:.1f} | Click -> Next", (10, h-18), 0, 0.42, (100,255,100), 1)
        ok, buf = cv2.imencode(".jpg", np.hstack((frame, panel)), [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            with st.lock: st.jpeg, st.frame_id = buf.tobytes(), st.frame_id + 1
    cap.release(); del model
    try: import torch; torch.cuda.empty_cache()
    except: pass
    with st.lock: st.jpeg = None