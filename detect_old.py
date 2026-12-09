from ultralytics import YOLO
import cv2
import os
from datetime import datetime
import winsound

# ===============================
# BEEP
# ===============================
def beep():
    try:
        winsound.Beep(2000, 500)
    except:
        print("\a")

# ===============================
# LOAD MODEL
# ===============================
model = YOLO(
    r"C:\Users\Dinesh R\OneDrive\Desktop\Construction_Safety_Monitor\runs\detect\train\weights\best.pt"
)

# ===============================
# SAVE FOLDER
# ===============================
save_folder = "violations"
os.makedirs(save_folder, exist_ok=True)

last_saved = None
last_beep = None
violation_count = 0

# ===============================
# CAMERA
# ===============================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera Error!")
    exit()

# ===============================
# MAIN LOOP
# ===============================
while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, conf=0.35, verbose=False)

    output = frame.copy()

    unsafe = False
    worker_detected = False
    current_violation = "NONE"

    for r in results:
        for box in r.boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls].lower()

            # Person
            if label == "person":
                worker_detected = True

            # Helmet
            if label == "helmet":
                color = (0, 255, 0)

            elif label == "no_helmet" or label == "no-helmet":
                color = (0, 0, 255)
                unsafe = True
                current_violation = "NO HELMET"

            # Vest
            elif label == "vest":
                color = (0, 255, 0)

            elif label == "no_vest" or label == "no-vest":
                color = (0, 0, 255)
                unsafe = True
                current_violation = "NO VEST"

            else:
                # Ignore every other class
                continue

            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

            cv2.putText(
                output,
                f"{label.upper()} {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )

    # ===============================
    # SAVE IMAGE
    # ===============================
    if unsafe and worker_detected:

        now = datetime.now()

        if last_saved is None or (now - last_saved).total_seconds() >= 5:

            filename = os.path.join(
                save_folder,
                now.strftime("Violation_%Y%m%d_%H%M%S.jpg"),
            )

            cv2.imwrite(filename, output)

            violation_count += 1

            last_saved = now

    # ===============================
    # BEEP
    # ===============================
    if unsafe and worker_detected:

        now = datetime.now()

        if last_beep is None or (now - last_beep).total_seconds() >= 2:

            beep()

            last_beep = now

    # ===============================
    # STATUS
    # ===============================
    status = "STATUS : SAFE"
    status_color = (0, 255, 0)

    if unsafe:
        status = "STATUS : UNSAFE"
        status_color = (0, 0, 255)

    worker_text = (
        "WORKER : DETECTED"
        if worker_detected
        else "WORKER : NOT DETECTED"
    )

    cv2.putText(
        output,
        status,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        status_color,
        3,
    )

    cv2.putText(
        output,
        worker_text,
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )

    cv2.putText(
        output,
        f"VIOLATION : {current_violation}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 165, 255),
        2,
    )

    cv2.putText(
        output,
        f"TOTAL VIOLATIONS : {violation_count}",
        (20, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )

    cv2.imshow("Construction Safety Monitor", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()