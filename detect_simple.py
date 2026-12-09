from ultralytics import YOLO
import cv2
import winsound
import time
import os
from datetime import datetime


# ==========================
# LOAD MODEL
# ==========================

model = YOLO(
    r"C:\Users\Dinesh R\OneDrive\Desktop\Construction_Safety_Monitor\runs\detect\train\weights\best.pt"
)



# ==========================
# BEEP FUNCTION
# ==========================

def beep():
    try:
        winsound.Beep(2000, 300)
    except:
        print("\a")



# ==========================
# SCREENSHOT FOLDER
# ==========================

save_folder = "violations"

os.makedirs(save_folder, exist_ok=True)


last_beep = 0
last_saved = 0



# ==========================
# CAMERA
# ==========================

cap = cv2.VideoCapture(0)


if not cap.isOpened():

    print("Cannot open camera")
    exit()



# ==========================
# MAIN LOOP
# ==========================

while True:


    ret, frame = cap.read()


    if not ret:
        break



    results = model(
        frame,
        conf=0.40,
        verbose=False
    )


    output = frame.copy()



    # ==========================
    # RESET STATUS
    # ==========================

    helmet = False
    vest = False
    violation = False


    # PPE COUNT RESET

    helmet_count = 0
    no_helmet_count = 0
    vest_count = 0
    no_vest_count = 0



    # ===========================================
    # PROJECT TITLE
    # ===========================================

    cv2.putText(
        output,
        "AI CONSTRUCTION SAFETY MONITOR",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255,255,255),
        4
    )


    cv2.putText(
        output,
        "AI CONSTRUCTION SAFETY MONITOR",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0,255,255),
        2
    )



    # ==========================
    # DETECTION
    # ==========================

    for r in results:


        for box in r.boxes:


            cls = int(box.cls[0])

            label = model.names[cls].lower()

            conf = float(box.conf[0])



            # ==========================
            # PPE COUNT
            # ==========================

            if label == "helmet":

                helmet_count += 1
                helmet = True


            elif label == "no-helmet":

                no_helmet_count += 1
                violation = True


            elif label == "vest":

                vest_count += 1
                vest = True


            elif label == "no-vest":

                no_vest_count += 1
                violation = True



            # Only PPE classes

            if label not in [
                "helmet",
                "no-helmet",
                "vest",
                "no-vest"
            ]:
                continue



            x1,y1,x2,y2 = map(
                int,
                box.xyxy[0]
            )



            # ==========================
            # COLOR
            # ==========================

            if label in [
                "helmet",
                "vest"
            ]:

                color = (0,255,0)


            else:

                color = (0,0,255)



                # ==========================
                # BEEP ALARM
                # ==========================

                if time.time() - last_beep > 2:

                    beep()

                    last_beep = time.time()



                # ==========================
                # SAVE IMAGE
                # ==========================

                if time.time() - last_saved > 5:


                    filename = os.path.join(
                        save_folder,
                        datetime.now().strftime(
                            "violation_%Y%m%d_%H%M%S.jpg"
                        )
                    )


                    cv2.imwrite(
                        filename,
                        output
                    )


                    print(
                        "Violation Saved:",
                        filename
                    )


                    last_saved = time.time()



            # ==========================
            # DRAW BOX
            # ==========================

            cv2.rectangle(
                output,
                (x1,y1),
                (x2,y2),
                color,
                2
            )



            # ==========================
            # LABEL
            # ==========================

            cv2.putText(
                output,
                f"{label.upper()} {conf:.2f}",
                (x1,y1-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )



    # ==========================
    # SAFETY SCORE
    # ==========================

    safety_score = 0


    if helmet:

        safety_score += 50


    if vest:

        safety_score += 50



    if violation:

        safety_score -= 50



    if safety_score < 0:

        safety_score = 0



    # ==========================
    # STATUS
    # ==========================

    if safety_score >= 70:

        status = "SAFE"
        status_color = (0,255,0)


    else:

        status = "DANGER"
        status_color = (0,0,255)



    cv2.putText(
        output,
        f"Safety Score: {safety_score}%",
        (20,90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        status_color,
        3
    )


    cv2.putText(
        output,
        f"STATUS: {status}",
        (20,130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        status_color,
        3
    )



    # ==========================
    # PPE COUNT DISPLAY
    # ==========================

    cv2.putText(
        output,
        f"Helmet: {helmet_count}  No Helmet: {no_helmet_count}",
        (20,175),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0,255,0) if no_helmet_count == 0 else (0,0,255),
        2
    )


    cv2.putText(
        output,
        f"Vest: {vest_count}  No Vest: {no_vest_count}",
        (20,210),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0,255,0) if no_vest_count == 0 else (0,0,255),
        2
    )



    # ==========================
    # SHOW
    # ==========================

    cv2.imshow(
        "Construction Safety Monitor",
        output
    )



    if cv2.waitKey(1) & 0xFF == ord("q"):

        break



# ==========================
# RELEASE
# ==========================

cap.release()

cv2.destroyAllWindows()