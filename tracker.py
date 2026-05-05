"""
Object Tracking Pipeline - Lab3
P3.4: Theo dõi đối tượng trong video
So sánh: CSRT vs KCF tracker
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, time, json

# Dòng 13 - trỏ đến folder lab3 của bạn
BASE = "E:/Download/CV_Lab3/lab3"

# Dòng 14 - nơi lưu kết quả
OUT  = "E:/Download/CV_Lab3/results"
os.makedirs(OUT, exist_ok=True)

# ── Ground-truth bounding boxes (x, y, w, h) tay chọn cho frame đầu ─────────
# Lựa chọn dựa trên khảo sát trực quan frame đầu của từng sequence
INIT_BBOX = {
    "kite-surf": (375, 100, 80, 80),    # người lướt ván diều
    "lab-coat":  (360, 60,  120, 300),  # người mặc áo blouse
    "libby":     (370, 130, 110, 230),  # con chó
    "pigs":      (380, 250, 180, 120),  # con lợn
    "shooting":  (430, 70,  120, 300),  # vận động viên bắn súng
    "soapbox":   (300, 180, 130, 200),  # xe soapbox
}

TRACKERS = {
    "CSRT": cv2.TrackerCSRT_create,
    "KCF":  cv2.TrackerKCF_create,
}

def load_frames(seq):
    folder = os.path.join(BASE, seq)
    names  = sorted(f for f in os.listdir(folder) if f.endswith('.jpg'))
    return [cv2.imread(os.path.join(folder, n)) for n in names], names

def run_tracker(seq, tracker_name, bbox_init):
    frames, names = load_frames(seq)
    tracker = TRACKERS[tracker_name]()
    ok = tracker.init(frames[0], bbox_init)

    boxes, successes, times = [bbox_init], [ok], []
    for frame in frames[1:]:
        t0 = time.perf_counter()
        ok, box = tracker.update(frame)
        times.append(time.perf_counter() - t0)
        boxes.append(box if ok else None)
        successes.append(ok)

    return frames, names, boxes, successes, times

def draw_tracking(frame, box, success, label, color):
    out = frame.copy()
    if success and box is not None:
        x, y, w, h = [int(v) for v in box]
        cv2.rectangle(out, (x, y), (x+w, y+h), color, 2)
        cv2.putText(out, label, (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    else:
        cv2.putText(out, f"{label}: LOST", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
    return out

def iou(b1, b2):
    if b1 is None or b2 is None:
        return 0.0
    x1,y1,w1,h1 = b1; x2,y2,w2,h2 = b2
    xa = max(x1,x2); ya = max(y1,y2)
    xb = min(x1+w1,x2+w2); yb = min(y1+h1,y2+h2)
    inter = max(0, xb-xa) * max(0, yb-ya)
    union = w1*h1 + w2*h2 - inter
    return inter/union if union > 0 else 0.0

# ── MAIN ─────────────────────────────────────────────────────────────────────
all_metrics = {}

for seq, bbox_init in INIT_BBOX.items():
    print(f"\n{'='*60}")
    print(f"Sequence: {seq}")
    seq_out = os.path.join(OUT, seq)
    os.makedirs(seq_out, exist_ok=True)

    results = {}
    for t_name in TRACKERS:
        print(f"  Running {t_name}...")
        frames, names, boxes, successes, times = run_tracker(seq, t_name, bbox_init)
        results[t_name] = dict(frames=frames, names=names,
                               boxes=boxes, successes=successes, times=times)

    # ── Tính IoU giữa CSRT và KCF (dùng CSRT làm ref) ────────────────────
    boxes_csrt = results["CSRT"]["boxes"]
    boxes_kcf  = results["KCF"]["boxes"]
    ious = [iou(b1, b2) for b1, b2 in zip(boxes_csrt, boxes_kcf)]

    n_frames = len(frames)
    success_rate = {t: sum(1 for s in results[t]["successes"] if s) / n_frames for t in TRACKERS}
    avg_time_ms  = {t: np.mean(results[t]["times"])*1000 for t in TRACKERS}

    all_metrics[seq] = {
        "n_frames":    n_frames,
        "success_rate": success_rate,
        "avg_time_ms":  avg_time_ms,
        "mean_iou_csrt_vs_kcf": float(np.mean(ious)),
    }
    print(f"  CSRT success: {success_rate['CSRT']*100:.1f}%  | {avg_time_ms['CSRT']:.1f}ms/frame")
    print(f"  KCF  success: {success_rate['KCF']*100:.1f}%  | {avg_time_ms['KCF']:.1f}ms/frame")
    print(f"  Mean IoU (CSRT vs KCF): {np.mean(ious):.3f}")

    # ── Lưu ảnh kết quả so sánh (frame đầu, giữa, cuối) ──────────────────
    COLORS = {"CSRT": (0,200,0), "KCF": (0,128,255)}
    key_frames = [0, n_frames//4, n_frames//2, 3*n_frames//4, n_frames-1]

    fig, axes = plt.subplots(len(key_frames), 2, figsize=(14, 4*len(key_frames)))
    fig.suptitle(f"Kết quả theo dõi: {seq}", fontsize=13, fontweight='bold')

    for row, fi in enumerate(key_frames):
        for col, t_name in enumerate(["CSRT","KCF"]):
            r = results[t_name]
            vis = draw_tracking(r["frames"][fi], r["boxes"][fi],
                                r["successes"][fi], t_name, COLORS[t_name])
            vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            axes[row][col].imshow(vis_rgb)
            axes[row][col].set_title(f"{t_name} | frame {fi} | "
                                     f"{'OK' if r['successes'][fi] else 'LOST'}", fontsize=9)
            axes[row][col].axis('off')

    plt.tight_layout()
    plt.savefig(f"{seq_out}/comparison.png", dpi=90, bbox_inches='tight')
    plt.close()

    # ── Vẽ quỹ đạo trung tâm đối tượng ──────────────────────────────────
    fig2, ax2 = plt.subplots(1, 1, figsize=(9, 5))
    first_frame_rgb = cv2.cvtColor(results["CSRT"]["frames"][0], cv2.COLOR_BGR2RGB)
    ax2.imshow(first_frame_rgb, alpha=0.4)

    for t_name, color_hex in [("CSRT","#00c800"), ("KCF","#0080ff")]:
        cx_list, cy_list = [], []
        for box, ok in zip(results[t_name]["boxes"], results[t_name]["successes"]):
            if ok and box is not None:
                x,y,w,h = box
                cx_list.append(x + w/2); cy_list.append(y + h/2)
        if cx_list:
            ax2.plot(cx_list, cy_list, '-o', markersize=3, linewidth=1.5,
                     label=t_name, color=color_hex)

    ax2.set_title(f"Quỹ đạo đối tượng: {seq}", fontsize=11)
    ax2.legend(); ax2.axis('off')
    plt.tight_layout()
    plt.savefig(f"{seq_out}/trajectory.png", dpi=90, bbox_inches='tight')
    plt.close()

    print(f"  Saved → {seq_out}/")

# ── Bảng tổng hợp kết quả ─────────────────────────────────────────────────
with open(f"{OUT}/metrics.json", "w") as f:
    json.dump(all_metrics, f, indent=2)

print("\n\n" + "="*60)
print("BẢNG TỔNG HỢP KẾT QUẢ")
print("="*60)
print(f"{'Sequence':<12} {'Frames':>6} | {'CSRT%':>6} {'KCF%':>6} | {'CSRT ms':>8} {'KCF ms':>8} | {'IoU':>6}")
print("-"*70)
for seq, m in all_metrics.items():
    sr = m["success_rate"]; at = m["avg_time_ms"]
    print(f"{seq:<12} {m['n_frames']:>6} | "
          f"{sr['CSRT']*100:>5.1f}% {sr['KCF']*100:>5.1f}% | "
          f"{at['CSRT']:>7.1f}ms {at['KCF']:>7.1f}ms | "
          f"{m['mean_iou_csrt_vs_kcf']:>5.3f}")
print("="*60)
