# main.py
import cv2
import numpy as np
import csv
import os
from tqdm import tqdm
from tracker_idtracker import IDTracker
from config import IO

# ---------------------------
# Utility: assign unique colors per ID
# ---------------------------
def get_color(idx):
    np.random.seed(idx)
    return tuple(int(x) for x in np.random.randint(0, 255, 3))


def main():
    input_video = IO.get("input_video", "Mice4-2.mkv")
    output_video = IO.get("output_video", "output_tracked4-2.mp4")
    output_csv = IO.get("output_csv", "trajectories4-2.csv")

    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        print("Error: Cannot open video file.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_video, fourcc, fps, (w, h))

    tracker = IDTracker(max_age=30, min_hits=3, descriptor_thresh=0.7)

    # CSV for saving results
    csv_file = open(output_csv, mode="w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["frame", "id", "x", "y", "w", "h"])

    for frame_id in tqdm(range(total_frames), desc="Processing"):
        ret, frame = cap.read()
        if not ret:
            break

        # ---------------------------
        # Preprocessing to detect animals
        # ---------------------------
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = []
        for cnt in contours:
            if cv2.contourArea(cnt) < 500:  # skip noise
                continue
            x, y, w_box, h_box = cv2.boundingRect(cnt)
            detections.append([x, y, w_box, h_box])

        # ---------------------------
        # Update tracker
        # ---------------------------
        tracks = tracker.update(detections, frame)

        # ---------------------------
        # Draw results
        # ---------------------------
        for tr in tracks:
            x, y, w_box, h_box, track_id = tr
            color = get_color(track_id)

            # Bounding box + ID
            cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), color, 2)
            cv2.putText(frame, f"ID {track_id}", (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Draw trajectory
            for tracker_obj in tracker.tracks:
                if tracker_obj.track_id == track_id:
                    pts = list(tracker_obj.trace)
                    for i in range(1, len(pts)):
                        p1 = (int(pts[i-1][0] + pts[i-1][2] / 2),
                              int(pts[i-1][1] + pts[i-1][3] / 2))
                        p2 = (int(pts[i][0] + pts[i][2] / 2),
                              int(pts[i][1] + pts[i][3] / 2))
                        cv2.line(frame, p1, p2, color, 2)

            # Save to CSV
            csv_writer.writerow([frame_id, track_id, x, y, w_box, h_box])

        out.write(frame)

    cap.release()
    out.release()
    csv_file.close()
    print(f"✅ Done! Results saved to {output_video} and {output_csv}")


# --- New, optional staged pipeline ---
def main_staged():
    """
    Optional entrypoint: segment -> refine -> gated track -> save
    Not invoked by default. Uses border filtering and appearance-aware assignment.
    """
    try:
        from detector_segment import SegmentDetector
        from tracker_idtracker import IDTrackerGated
        from config import IO, DETECTOR, TRACKER_GATED, FLAGS, apply_seeds
    except Exception:
        print("Staged pipeline dependencies not available.")
        return

    apply_seeds()

    input_video = IO.get("input_video", "Mice4.mkv")
    output_video = IO.get("output_video", "output_tracked4.mp4")
    output_csv = IO.get("output_csv", "trajectories4.csv")

    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        print("Error: Cannot open video file.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_video, fourcc, fps, (W, H))

    det = SegmentDetector(min_area=DETECTOR.get("min_area", 200))
    trk = IDTrackerGated(
        max_age=TRACKER_GATED.get("max_age", 30),
        min_hits=TRACKER_GATED.get("min_hits", 3),
        min_iou_gate=TRACKER_GATED.get("min_iou_gate", 0.1),
        max_center_speed=TRACKER_GATED.get("max_center_speed", 100.0),
        w_motion=TRACKER_GATED.get("w_motion", 0.5),
        w_appearance=TRACKER_GATED.get("w_appearance", 0.5),
        max_cost=TRACKER_GATED.get("max_cost", 0.7),
        fingerprint_alpha=TRACKER_GATED.get("fingerprint_alpha", 0.2),
    )

    csv_file = open(output_csv, mode="w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["frame", "id", "x", "y", "w", "h"])

    border_margin = 5  # pixels to treat as border to suppress frame border detections

    for frame_id in tqdm(range(total_frames), desc="Processing (staged)"):
        ret, frame = cap.read()
        if not ret:
            break

        # Detect (normalized, opt-in)
        blobs = det.detect_normalized(frame, frame_id=frame_id, normalize=DETECTOR.get("use_normalized", True))

        # Filter out border-touching blobs (outer frame artifacts)
        filtered_boxes = []
        filtered_masks = []
        for b in blobs:
            x, y, w_box, h_box = b.as_bbox()
            # touches border?
            touches_border = (x <= border_margin or y <= border_margin or
                              x + w_box >= W - border_margin or
                              y + h_box >= H - border_margin)
            if touches_border:
                continue
            filtered_boxes.append([x, y, w_box, h_box])
            filtered_masks.append(b.mask)

        # Track with gating + fingerprint
        tracks = trk.update(filtered_boxes, frame, masks=filtered_masks)

        # Draw
        draw_traj = FLAGS.get("draw_trajectories", True)
        for tr in tracks:
            x, y, w_box, h_box, tid = tr
            color = get_color(tid)
            cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), color, 2)
            cv2.putText(frame, f"ID {tid}", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            if draw_traj:
                for tobj in trk.tracks:
                    if tobj.track_id == tid:
                        pts = list(tobj.trace)
                        for i in range(1, len(pts)):
                            p1 = (int(pts[i-1][0] + pts[i-1][2] / 2), int(pts[i-1][1] + pts[i-1][3] / 2))
                            p2 = (int(pts[i][0] + pts[i][2] / 2), int(pts[i][1] + pts[i][3] / 2))
                            cv2.line(frame, p1, p2, color, 2)

            csv_writer.writerow([frame_id, tid, x, y, w_box, h_box])

        out.write(frame)

    cap.release()
    out.release()
    csv_file.close()
    print(f"Done! Results saved to {output_video} and {output_csv}")


if __name__ == "__main__":
    main()
