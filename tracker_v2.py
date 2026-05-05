"""
=============================================================
Object Tracking Pipeline - Lab 3  (Phiên bản 2)
=============================================================
Phương pháp 1: Lucas-Kanade Pyramid (kiến thức nền Mục 6.2.2-6.2.3)
Phương pháp 2: SiamFC - Siamese Fully-Convolutional Network (Deep Learning)
Phương pháp 3: CSRT (OpenCV baseline để tham chiếu)
=============================================================
"""

import cv2
import numpy as np
import os, time, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch
import torch.nn as nn
import torch.nn.functional as F

# Dòng 13 - trỏ đến folder lab3 của bạn
BASE = "E:/Download/CV_Lab3/lab3"

# Dòng 14 - nơi lưu kết quả
OUT  = "E:/Download/CV_Lab3/results2"
os.makedirs(OUT, exist_ok=True)

# ── Bounding box khởi tạo (x, y, w, h) ──────────────────────────────────────
INIT_BBOX = {
    "kite-surf": (375, 100, 80, 80),
    "lab-coat":  (360, 60,  120, 300),
    "libby":     (370, 130, 110, 230),
    "pigs":      (380, 250, 180, 120),
    "shooting":  (430, 70,  120, 300),
    "soapbox":   (300, 180, 130, 200),
}

# ═══════════════════════════════════════════════════════════════════════════
# 1. Lucas-Kanade Pyramid Tracker
# ═══════════════════════════════════════════════════════════════════════════
class LKPyramidTracker:
    """
    Theo dõi đối tượng dùng Pyramid Lucas-Kanade Optical Flow.

    Quy trình:
    1. Phát hiện keypoints (góc Shi-Tomasi) trong vùng bbox ban đầu
    2. Dùng cv2.calcOpticalFlowPyrLK (Pyramid LK) để track keypoints
    3. Lọc outlier bằng RANSAC (findHomography hoặc estimateAffinePartial2D)
    4. Cập nhật bbox dựa trên median shift của các inlier
    5. Cập nhật lại keypoints định kỳ để tránh drift
    """

    # Tham số Shi-Tomasi
    FEATURE_PARAMS = dict(maxCorners=100, qualityLevel=0.01,
                          minDistance=5, blockSize=7)
    # Tham số Pyramid LK
    LK_PARAMS = dict(winSize=(21, 21),          # cửa sổ tìm kiếm cục bộ
                     maxLevel=3,                 # số tầng pyramid
                     criteria=(cv2.TERM_CRITERIA_EPS |
                                cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    def __init__(self, reinit_interval=15, min_points=5):
        self.reinit_interval = reinit_interval  # số frame tái khởi tạo keypoints
        self.min_points      = min_points       # ngưỡng tối thiểu điểm để theo dõi
        self.frame_count     = 0

    def init(self, frame, bbox):
        self.bbox   = list(map(float, bbox))
        self.prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.pts    = self._detect_points(self.prev_gray, self.bbox)
        self.frame_count = 0
        return self.pts is not None and len(self.pts) >= self.min_points

    def _detect_points(self, gray, bbox):
        """Phát hiện góc Shi-Tomasi bên trong bbox"""
        x, y, w, h = [int(v) for v in bbox]
        mask = np.zeros_like(gray)
        mask[y:y+h, x:x+w] = 255
        pts = cv2.goodFeaturesToTrack(gray, mask=mask, **self.FEATURE_PARAMS)
        return pts

    def update(self, frame):
        self.frame_count += 1
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.pts is None or len(self.pts) < self.min_points:
            return False, self.bbox

        # ── Bước 1: Pyramid LK optical flow ──────────────────────────────
        pts1, status, err = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, curr_gray, self.pts, None, **self.LK_PARAMS)

        if pts1 is None:
            return False, self.bbox

        good_prev = self.pts[status[:, 0] == 1]
        good_curr = pts1[status[:, 0] == 1]

        if len(good_curr) < self.min_points:
            return False, self.bbox

        # ── Bước 2: Ước lượng affine transform (lọc outlier RANSAC) ──────
        M, inliers = cv2.estimateAffinePartial2D(
            good_prev, good_curr, method=cv2.RANSAC, ransacReprojThreshold=3.0)

        if M is None or (inliers is not None and inliers.sum() < self.min_points):
            # Fallback: median shift đơn giản
            dx = float(np.median(good_curr[:, 0, 0] - good_prev[:, 0, 0]))
            dy = float(np.median(good_curr[:, 0, 1] - good_prev[:, 0, 1]))
            x, y, w, h = self.bbox
            self.bbox = [x + dx, y + dy, w, h]
        else:
            # Áp dụng affine transform lên 4 góc bbox
            x, y, w, h = self.bbox
            corners = np.float32([[x, y], [x+w, y], [x, y+h], [x+w, y+h]])
            corners_t = cv2.transform(corners.reshape(-1, 1, 2), M).reshape(-1, 2)
            x_new = float(corners_t[:, 0].min())
            y_new = float(corners_t[:, 1].min())
            w_new = float(corners_t[:, 0].max() - x_new)
            h_new = float(corners_t[:, 1].max() - y_new)
            self.bbox = [x_new, y_new, w_new, h_new]

        # ── Bước 3: Cập nhật keypoints ───────────────────────────────────
        if inliers is not None:
            self.pts = good_curr[inliers[:, 0] == 1].reshape(-1, 1, 2)
        else:
            self.pts = good_curr.reshape(-1, 1, 2)

        # Tái phát hiện keypoints định kỳ (tránh drift dài hạn)
        if self.frame_count % self.reinit_interval == 0 or len(self.pts) < self.min_points:
            new_pts = self._detect_points(curr_gray, self.bbox)
            if new_pts is not None and len(new_pts) >= self.min_points:
                self.pts = new_pts

        self.prev_gray = curr_gray
        return True, tuple(self.bbox)


# ═══════════════════════════════════════════════════════════════════════════
# 2. SiamFC Tracker (Siamese Fully-Convolutional Network)
# ═══════════════════════════════════════════════════════════════════════════
class SiamFCBackbone(nn.Module):
    """
    AlexNet-style backbone cho SiamFC.
    5 tầng Conv không có fully-connected layer.
    Theo: Bertinetto et al. "Fully-Convolutional Siamese Networks
          for Object Tracking", ECCV 2016.
    """
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 96, 11, stride=2, bias=False),
            nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2))
        self.layer2 = nn.Sequential(
            nn.Conv2d(96, 256, 5, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2))
        self.layer3 = nn.Sequential(
            nn.Conv2d(256, 384, 3, bias=False),
            nn.BatchNorm2d(384), nn.ReLU(inplace=True))
        self.layer4 = nn.Sequential(
            nn.Conv2d(384, 384, 3, bias=False),
            nn.BatchNorm2d(384), nn.ReLU(inplace=True))
        self.layer5 = nn.Conv2d(384, 256, 3, bias=False)
        self._init_weights()

    def _init_weights(self):
        """Khởi tạo trọng số bằng Kaiming He initialization"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        return x


class SiamFCTracker:
    """
    SiamFC Tracker với pretrained-style feature extractor.

    Nguyên lý hoạt động:
    - Template z: patch 127×127 cắt ra từ vùng bbox frame đầu
    - Search region x: patch 255×255 cắt ra xung quanh vị trí dự đoán
    - Cross-correlation: trượt template feat lên search feat → score map
    - Đỉnh score map → vị trí đối tượng mới
    - Cập nhật template theo thời gian (linear interpolation)
    """

    TEMPLATE_SIZE = 127     # kích thước patch template (z)
    SEARCH_SIZE   = 255     # kích thước patch tìm kiếm (x)
    CONTEXT_AMOUNT = 0.5    # hệ số ngữ cảnh xung quanh đối tượng
    SCALE_STEP    = 1.0375  # bước tỉ lệ (scale pyramid)
    NUM_SCALES    = 3       # số tỉ lệ tìm kiếm
    SCALE_LR      = 0.59    # learning rate cập nhật tỉ lệ
    TEMPLATE_LR   = 0.015   # learning rate cập nhật template
    SCORE_UPSCALE = 17      # upscale score map để định vị chính xác hơn

    def __init__(self):
        self.device = torch.device('cpu')
        self.net    = SiamFCBackbone().to(self.device)
        self.net.eval()
        self.scales = self.SCALE_STEP ** np.arange(
            -(self.NUM_SCALES // 2), self.NUM_SCALES // 2 + 1)

    def _context_size(self, w, h):
        """Tính kích thước ngữ cảnh theo công thức SiamFC gốc"""
        wc = w + self.CONTEXT_AMOUNT * (w + h)
        hc = h + self.CONTEXT_AMOUNT * (w + h)
        return wc, hc

    def _crop_patch(self, frame, cx, cy, size, scale=1.0):
        """Cắt patch kích thước size×size xung quanh (cx, cy)"""
        sz = int(round(size * scale))
        h, w = frame.shape[:2]
        x1 = int(round(cx - sz / 2))
        y1 = int(round(cy - sz / 2))
        x2 = x1 + sz
        y2 = y1 + sz
        # Padding nếu ra ngoài biên
        pad_l = max(0, -x1); pad_t = max(0, -y1)
        pad_r = max(0, x2 - w); pad_b = max(0, y2 - h)
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(w, x2); y2 = min(h, y2)
        patch = frame[y1:y2, x1:x2]
        if pad_l+pad_r+pad_t+pad_b > 0:
            avg = tuple(map(int, frame.mean(axis=(0,1))))
            patch = cv2.copyMakeBorder(patch, pad_t, pad_b, pad_l, pad_r,
                                       cv2.BORDER_CONSTANT, value=avg)
        return cv2.resize(patch, (size, size))

    def _preprocess(self, img):
        """Chuẩn hóa ảnh → tensor [1,3,H,W]"""
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img  = img[:,:,::-1].astype(np.float32) / 255.0  # BGR→RGB, /255
        img  = (img - mean) / std
        img  = img.transpose(2, 0, 1)                    # HWC→CHW
        return torch.from_numpy(img).unsqueeze(0).to(self.device)

    def init(self, frame, bbox):
        x, y, w, h = bbox
        self.cx   = x + w / 2
        self.cy   = y + h / 2
        self.w    = w
        self.h    = h
        self.scale = 1.0

        # Tính kích thước template có ngữ cảnh
        wc, hc = self._context_size(w, h)
        s  = np.sqrt(wc * hc)
        # Tỉ lệ crop: TEMPLATE_SIZE / s
        self.template_scale = self.TEMPLATE_SIZE / s

        # Crop và encode template
        tmpl = self._crop_patch(frame, self.cx, self.cy,
                                 self.TEMPLATE_SIZE)
        with torch.no_grad():
            self.z_feat = self.net(self._preprocess(tmpl))  # [1,256,6,6]
        self.z_feat_running = self.z_feat.clone()
        return True

    def update(self, frame):
        # Tính kích thước search region
        wc, hc = self._context_size(self.w, self.h)
        s  = np.sqrt(wc * hc)
        search_scale_base = self.SEARCH_SIZE / s

        best_score = -np.inf
        best_scale_idx = self.NUM_SCALES // 2
        score_maps = []

        with torch.no_grad():
            for i, sc in enumerate(self.scales):
                # Crop search region ở tỉ lệ sc
                x_patch = self._crop_patch(
                    frame, self.cx, self.cy,
                    self.SEARCH_SIZE,
                    scale=sc / search_scale_base * self.scale)
                x_feat = self.net(self._preprocess(x_patch))  # [1,256,22,22]
                # Cross-correlation
                score = F.conv2d(x_feat, self.z_feat_running)  # [1,1,17,17]
                score = score.squeeze().cpu().numpy()
                score_maps.append(score)
                # Upscale và tìm đỉnh
                score_up = cv2.resize(score,
                    (self.SCORE_UPSCALE * score.shape[1],
                     self.SCORE_UPSCALE * score.shape[0]),
                    interpolation=cv2.INTER_CUBIC)
                max_val = score_up.max()
                if max_val > best_score:
                    best_score = max_val
                    best_scale_idx = i
                    best_score_map = score_up

        # Tính displacement từ đỉnh score map
        sc = self.scales[best_scale_idx]
        fy, fx = np.unravel_index(best_score_map.argmax(), best_score_map.shape)
        # Chuyển về offset pixel trong search region
        disp_x = (fx - best_score_map.shape[1] / 2) / self.SCORE_UPSCALE
        disp_y = (fy - best_score_map.shape[0] / 2) / self.SCORE_UPSCALE
        # Chuyển về tọa độ ảnh gốc
        stride = 8  # tổng stride của backbone
        disp_x *= stride
        disp_y *= stride

        # Tỉ lệ giữa search patch và ảnh gốc
        ratio = (self.SEARCH_SIZE / (s / (sc / search_scale_base * self.scale)))
        self.cx += disp_x / (ratio if ratio > 0 else 1) * 2
        self.cy += disp_y / (ratio if ratio > 0 else 1) * 2

        # Cập nhật tỉ lệ đối tượng (scale adaptation)
        self.scale = (1 - self.SCALE_LR) * self.scale + self.SCALE_LR * sc
        self.w  = max(10, self.w  * sc)
        self.h  = max(10, self.h  * sc)

        # Cập nhật template (online update)
        self.z_feat_running = (
            (1 - self.TEMPLATE_LR) * self.z_feat_running +
            self.TEMPLATE_LR * self.z_feat)

        x = self.cx - self.w / 2
        y = self.cy - self.h / 2
        return True, (float(x), float(y), float(self.w), float(self.h))


# ═══════════════════════════════════════════════════════════════════════════
# Utility functions
# ═══════════════════════════════════════════════════════════════════════════
def load_frames(seq):
    folder = os.path.join(BASE, seq)
    names  = sorted(f for f in os.listdir(folder) if f.endswith('.jpg'))
    return [cv2.imread(os.path.join(folder, n)) for n in names], names

def iou(b1, b2):
    if b1 is None or b2 is None: return 0.0
    x1,y1,w1,h1 = b1; x2,y2,w2,h2 = b2
    xa=max(x1,x2); ya=max(y1,y2)
    xb=min(x1+w1,x2+w2); yb=min(y1+h1,y2+h2)
    inter=max(0,xb-xa)*max(0,yb-ya)
    union=w1*h1+w2*h2-inter
    return inter/union if union>0 else 0.0

def run_tracker(name, tracker_obj, frames, bbox_init):
    ok = tracker_obj.init(frames[0], bbox_init)
    boxes    = [bbox_init]
    successes= [bool(ok)]
    times    = []
    for frame in frames[1:]:
        t0 = time.perf_counter()
        ok, box = tracker_obj.update(frame)
        times.append(time.perf_counter() - t0)
        boxes.append(box if ok else None)
        successes.append(bool(ok))
    return boxes, successes, times


def save_tracking_video(frames, boxes, successes, output_path, method_name, color):
    """Ghi video với bounding box theo dõi và trạng thái OK / LOST."""
    if not frames:
        return
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, 20.0, (width, height))
    for frame, box, ok in zip(frames, boxes, successes):
        img = frame.copy()
        label = method_name
        if ok and box is not None:
            x, y, w, h = [int(v) for v in box]
            cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
            cv2.putText(img, label, (x, max(0, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        else:
            cv2.putText(img, f"{label} LOST", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        writer.write(img)
    writer.release()

METHODS = {
    "LK-Pyramid": lambda: LKPyramidTracker(),
    "SiamFC":     lambda: SiamFCTracker(),
    "CSRT":       lambda: cv2.TrackerCSRT_create(),
}
COLORS = {
    "LK-Pyramid": (0, 200, 50),
    "SiamFC":     (255, 140, 0),
    "CSRT":       (50, 50, 255),
}

# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════
all_metrics = {}

for seq, bbox_init in INIT_BBOX.items():
    print(f"\n{'='*60}\nSequence: {seq}")
    seq_out = os.path.join(OUT, seq)
    os.makedirs(seq_out, exist_ok=True)

    frames, names = load_frames(seq)
    results = {}

    for method_name, make_tracker in METHODS.items():
        print(f"  [{method_name}] running...", end=' ', flush=True)
        tracker = make_tracker()
        boxes, successes, times = run_tracker(method_name, tracker, frames, bbox_init)
        results[method_name] = dict(boxes=boxes, successes=successes, times=times)
        video_path = os.path.join(seq_out, f"{method_name}.mp4")
        save_tracking_video(frames, boxes, successes, video_path, method_name, COLORS[method_name])
        sr = sum(1 for s in successes if s) / len(successes) * 100
        ms = np.mean(times)*1000 if times else 0
        print(f"success={sr:.1f}%  {ms:.1f}ms/frame  saved_video={method_name}.mp4")

    n = len(frames)
    # Metrics
    all_metrics[seq] = {"n_frames": n}
    for m in METHODS:
        sr  = sum(1 for s in results[m]["successes"] if s) / n * 100
        ms  = np.mean(results[m]["times"])*1000 if results[m]["times"] else 0
        all_metrics[seq][m] = {"success_rate": sr, "avg_ms": ms}

    # ── Ảnh so sánh 3 phương pháp ────────────────────────────────────────
    key_frames = [0, n//4, n//2, 3*n//4, n-1]
    fig, axes = plt.subplots(len(key_frames), 3, figsize=(18, 4*len(key_frames)))
    fig.suptitle(f"So sánh LK-Pyramid | SiamFC | CSRT  —  {seq}",
                 fontsize=13, fontweight='bold')

    for row, fi in enumerate(key_frames):
        for col, method in enumerate(["LK-Pyramid", "SiamFC", "CSRT"]):
            r = results[method]
            img = frames[fi].copy()
            box = r["boxes"][fi]
            ok  = r["successes"][fi]
            color = COLORS[method]
            if ok and box is not None:
                x,y,w,h = [int(v) for v in box]
                cv2.rectangle(img,(x,y),(x+w,y+h),color,2)
                cv2.putText(img, method,(x,max(0,y-6)),
                            cv2.FONT_HERSHEY_SIMPLEX,0.55,color,2)
            else:
                cv2.putText(img,"LOST",(10,30),
                            cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,0,255),2)
            axes[row][col].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axes[row][col].set_title(
                f"{method} | frame {fi} | {'OK' if ok else 'LOST'}", fontsize=8)
            axes[row][col].axis('off')

    plt.tight_layout()
    plt.savefig(f"{seq_out}/comparison3.png", dpi=90, bbox_inches='tight')
    plt.close()

    # ── Quỹ đạo 3 phương pháp ────────────────────────────────────────────
    fig2, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(cv2.cvtColor(frames[0], cv2.COLOR_BGR2RGB), alpha=0.35)
    for method in METHODS:
        cx_list, cy_list = [], []
        for box, ok in zip(results[method]["boxes"], results[method]["successes"]):
            if ok and box is not None:
                x,y,w,h = box
                cx_list.append(x+w/2); cy_list.append(y+h/2)
        if cx_list:
            color_hex = "#{:02x}{:02x}{:02x}".format(*COLORS[method][::-1])
            ax.plot(cx_list, cy_list, '-o', markersize=2.5, lw=1.5,
                    label=method, color=color_hex)
    ax.set_title(f"Quỹ đạo đối tượng: {seq}", fontsize=11)
    ax.legend(loc='upper right'); ax.axis('off')
    plt.tight_layout()
    plt.savefig(f"{seq_out}/trajectory3.png", dpi=90, bbox_inches='tight')
    plt.close()
    print(f"  → Saved {seq_out}/")

# ── Biểu đồ tổng hợp ─────────────────────────────────────────────────────
seqs  = list(all_metrics.keys())
meths = list(METHODS.keys())
x     = np.arange(len(seqs)); w = 0.25
color_list = ["#00c832", "#ff8c00", "#3232ff"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))
fig.suptitle("So sánh 3 phương pháp theo dõi", fontsize=14, fontweight='bold')

for i, (m, c) in enumerate(zip(meths, color_list)):
    sr = [all_metrics[s][m]["success_rate"] for s in seqs]
    ax1.bar(x + (i-1)*w, sr, w, label=m, color=c, alpha=0.85)
ax1.set_title("Success Rate (%)", fontweight='bold')
ax1.set_xticks(x); ax1.set_xticklabels(seqs, rotation=20, ha='right')
ax1.set_ylim(0, 115); ax1.legend()

for i, (m, c) in enumerate(zip(meths, color_list)):
    ms = [all_metrics[s][m]["avg_ms"] for s in seqs]
    ax2.bar(x + (i-1)*w, ms, w, label=m, color=c, alpha=0.85)
ax2.set_title("Tốc độ xử lý (ms/frame) – thấp hơn tốt hơn", fontweight='bold')
ax2.set_xticks(x); ax2.set_xticklabels(seqs, rotation=20, ha='right')
ax2.legend()

plt.tight_layout()
plt.savefig(f"{OUT}/summary3.png", dpi=110, bbox_inches='tight')
plt.close()

# ── Bảng kết quả ─────────────────────────────────────────────────────────
with open(f"{OUT}/metrics3.json","w") as f:
    json.dump(all_metrics, f, indent=2)

print("\n" + "="*70)
print(f"{'Sequence':<12} | {'LK%':>5} {'Siam%':>6} {'CSRT%':>6} | "
      f"{'LK ms':>6} {'Siam ms':>8} {'CSRT ms':>8}")
print("-"*70)
for seq in seqs:
    m = all_metrics[seq]
    print(f"{seq:<12} | "
          f"{m['LK-Pyramid']['success_rate']:>5.1f} "
          f"{m['SiamFC']['success_rate']:>6.1f} "
          f"{m['CSRT']['success_rate']:>6.1f} | "
          f"{m['LK-Pyramid']['avg_ms']:>6.1f} "
          f"{m['SiamFC']['avg_ms']:>8.1f} "
          f"{m['CSRT']['avg_ms']:>8.1f}")
print("="*70)
