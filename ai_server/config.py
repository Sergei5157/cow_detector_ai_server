MODEL_PATH = "/home/sergey/cowdetector/cow_detector_ai/runs/pose/train-14-tuned/weights/best.pt"
STATS_FILE = "/home/sergey/cowdetector/ai_stream/daily_stats.json"
MILKING_FILE = "/home/sergey/cowdetector/ai_stream/milking_log.json"
HEATMAP_FILE = "/home/sergey/cowdetector/ai_stream/heatmap_daily.json"
CAMS = ["cam1_main", "cam2_main", "cam3_main", "cam4_main"]
EDGES = [(0,1),(1,2),(2,3),(3,4),(4,5),(3,6)]
COLORS = [(0,255,255),(0,165,255),(255,0,255),(255,255,0),(255,100,100),(100,255,100),(0,0,255)]

ZONES_FILE = "/home/sergey/cowdetector/ai_stream/zones_config.json"
LAME_VIDEO_DIR = "/home/sergey/cowdetector/ai_stream/lameness_clips/"
LAME_FILE = "/home/sergey/cowdetector/ai_stream/lameness_log.json"
LAME_ARCHIVE_DAYS = 14
ALERTS_FILE = "/home/sergey/cowdetector/ai_stream/alerts.json"
ALERT_IMG_DIR = "/home/sergey/cowdetector/ai_stream/alert_images/"

ZONE_LABELS = {0: "стойло", 1: "активность"}
EMBED_LAYER = 21
LOST_TTL = 1800
TRACK_TIMEOUT = 30.0