import cv2
import numpy as np
import json
from datetime import datetime
from ultralytics import YOLO

# 1. HELPER FUNCTIONS
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180.0 else angle


def draw_exercise_skeleton(image, keypoints, conf, color=(0, 255, 0)):
    """Draws custom clean lines and keypoints for leg joints only."""
    # Joint pairs for legs: (Hip-Knee, Knee-Ankle)
    leg_connections = [
        (11, 13), (13, 15),  # Left leg
        (12, 14), (14, 16)   # Right leg
    ]
    
    # Draw bone connections
    for p1, p2 in leg_connections:
        if conf[p1] > 0.5 and conf[p2] > 0.5:
            pt1 = (int(keypoints[p1][0]), int(keypoints[p1][1]))
            pt2 = (int(keypoints[p2][0]), int(keypoints[p2][1]))
            cv2.line(image, pt1, pt2, color, 3, cv2.LINE_AA)

    # Draw joint nodes
    for joint_idx in [11, 12, 13, 14, 15, 16]:
        if conf[joint_idx] > 0.5:
            pt = (int(keypoints[joint_idx][0]), int(keypoints[joint_idx][1]))
            cv2.circle(image, pt, 6, (255, 255, 255), -1, cv2.LINE_AA)  # White fill
            cv2.circle(image, pt, 8, color, 2, cv2.LINE_AA)            # Colored outline


# 2. EXERCISE TRACKERS
class HighKneeTracker:
    def __init__(self, target_angle=125, reset_angle=145):
        self.target_angle = target_angle
        self.reset_angle = reset_angle
        self.counter = 0
        self.stage = None
        self.form_feedback = "Good Form"
        self.bad_form_count = 0
        self.min_angle_reached = 180

    def process_frame(self, keypoints, conf):
        if conf is None or len(conf) < 17:
            return

        left_valid = conf[11] > 0.5 and conf[13] > 0.5 and conf[15] > 0.5
        right_valid = conf[12] > 0.5 and conf[14] > 0.5 and conf[16] > 0.5

        active_angle = None
        if left_valid:
            active_angle = calculate_angle(keypoints[11].tolist(), keypoints[13].tolist(), keypoints[15].tolist())
        if right_valid:
            angle_right = calculate_angle(keypoints[12].tolist(), keypoints[14].tolist(), keypoints[16].tolist())
            if active_angle is None or angle_right < active_angle:
                active_angle = angle_right

        if active_angle is not None:
            if active_angle < self.min_angle_reached:
                self.min_angle_reached = active_angle

            if 125 <= active_angle <= 140 and self.stage == "UP":
                self.form_feedback = "Lift Knee Higher!"

            if active_angle < self.target_angle:
                self.stage = "UP"
                self.form_feedback = "Good Height!"
                
            if active_angle > self.reset_angle and self.stage == "UP":
                self.stage = "DOWN"
                if self.min_angle_reached <= self.target_angle:
                    self.counter += 1
                else:
                    self.bad_form_count += 1
                self.min_angle_reached = 180


class SquatTracker:
    def __init__(self, target_angle=100, reset_angle=150):
        self.target_angle = target_angle
        self.reset_angle = reset_angle
        self.counter = 0
        self.stage = None
        self.form_feedback = "Good Form"
        self.bad_form_count = 0
        self.min_angle_reached = 180

    def process_frame(self, keypoints, conf):
        if conf is None or len(conf) < 17:
            return

        left_valid = conf[11] > 0.5 and conf[13] > 0.5 and conf[15] > 0.5
        right_valid = conf[12] > 0.5 and conf[14] > 0.5 and conf[16] > 0.5

        if left_valid and right_valid:
            angle_left = calculate_angle(keypoints[11].tolist(), keypoints[13].tolist(), keypoints[15].tolist())
            angle_right = calculate_angle(keypoints[12].tolist(), keypoints[14].tolist(), keypoints[16].tolist())
            avg_angle = (angle_left + angle_right) / 2.0

            if avg_angle < self.min_angle_reached:
                self.min_angle_reached = avg_angle

            if 105 <= avg_angle <= 130 and self.stage == "DOWN":
                self.form_feedback = "Squat Lower!"

            if avg_angle < self.target_angle:
                self.stage = "DOWN"
                self.form_feedback = "Good Depth!"

            if avg_angle > self.reset_angle and self.stage == "DOWN":
                self.stage = "UP"
                if self.min_angle_reached <= self.target_angle:
                    self.counter += 1
                else:
                    self.bad_form_count += 1
                self.min_angle_reached = 180


# 3. TERMINAL PROMPT
print("\n=== POSE TRACKER SETUP ===")
print("1: High Knees")
print("2: Squats")
choice = input("Enter choice (1 or 2): ").strip()

if choice == '2':
    tracker = SquatTracker(target_angle=100, reset_angle=150)
    exercise_name = "Squats"
else:
    tracker = HighKneeTracker(target_angle=125, reset_angle=145)
    exercise_name = "High Knees"


# 4. MAIN VIDEO LOOP
model = YOLO('yolov8n-pose.pt')
cap = cv2.VideoCapture("test 2.mp4")
frame_count = 0
annotated_frame = None

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    frame = cv2.resize(frame, (640, 480))

    if frame_count % 2 == 0:
        # We start with a fresh copy of the frame instead of using results[0].plot()
        annotated_frame = frame.copy()
        results = model(frame, classes=0, verbose=False)

        if results[0].keypoints is not None and len(results[0].keypoints.xy) > 0:
            xy = results[0].keypoints.xy[0]
            conf = results[0].keypoints.conf[0]
            
            # Process rep counting logic
            tracker.process_frame(xy, conf)

            # Determine visual color based on form
            status_color = (0, 255, 0) if "Good" in tracker.form_feedback else (0, 0, 255)

            # Draw custom skeleton overlay
            draw_exercise_skeleton(annotated_frame, xy, conf, color=status_color)
    else:
        if annotated_frame is None:
            annotated_frame = frame.copy()

    # UI Display Cards
    status_color = (0, 255, 0) if "Good" in tracker.form_feedback else (0, 0, 255)

    # Top Metrics Box
    cv2.rectangle(annotated_frame, (0, 0), (380, 80), (245, 117, 16), -1)
    cv2.putText(annotated_frame, f'EXERCISE: {exercise_name.upper()}', (15, 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    
    cv2.putText(annotated_frame, 'REPS', (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(annotated_frame, str(tracker.counter), (15, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.putText(annotated_frame, 'STAGE', (140, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(annotated_frame, str(tracker.stage), (140, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

    # Form Alert Banner
    cv2.putText(annotated_frame, f"Form: {tracker.form_feedback}", (15, 110), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2, cv2.LINE_AA)

    cv2.imshow('Pose & Form Analyzer', annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


# 5. LOGGING & SUMMARY
total_attempts = tracker.counter + tracker.bad_form_count
accuracy = (tracker.counter / total_attempts * 100) if total_attempts > 0 else 0

log_data = {
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "exercise": exercise_name,
    "valid_reps": tracker.counter,
    "bad_reps": tracker.bad_form_count,
    "accuracy_rate": round(accuracy, 2)
}

with open("workout_log.json", "a") as f:
    f.write(json.dumps(log_data) + "\n")

print("\n" + "="*30)
print(f"   {exercise_name.upper()} SESSION SUMMARY   ")
print("="*30)
print(f"Valid Reps: {tracker.counter}")
print(f"Bad Reps:   {tracker.bad_form_count}")
print(f"Accuracy:   {accuracy:.1f}%")
print("Saved summary to workout_log.json")
print("="*30)