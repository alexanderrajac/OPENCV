import cv2
import mediapipe as mp
import numpy as np
import math

# ----------------------------
# INITIAL SETUP
# ----------------------------
cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8,
    model_complexity=1
)

mp_draw = mp.solutions.drawing_utils

# Canvas
frame_width = 640
frame_height = 480
canvas = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)

prev_x, prev_y = 0, 0
smoothening = 7
draw_color = (0, 255, 0)

# ----------------------------
# HELPER FUNCTION
# ----------------------------
def fingers_up(lm):
    fingers = []
    fingers.append(lm[8].y < lm[6].y)   # index
    fingers.append(lm[12].y < lm[10].y) # middle
    fingers.append(lm[16].y < lm[14].y) # ring
    return fingers

# ----------------------------
# MAIN LOOP
# ----------------------------
while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (frame_width, frame_height))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    # Draw color palette
    cv2.rectangle(frame, (0,0), (100,60), (255,0,0), -1)
    cv2.rectangle(frame, (100,0), (200,60), (0,255,0), -1)
    cv2.rectangle(frame, (200,0), (300,60), (0,0,255), -1)
    cv2.putText(frame,"Colors",(320,40),
                cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            lm = hand.landmark

            x_index = int(lm[8].x * frame_width)
            y_index = int(lm[8].y * frame_height)

            fingers = fingers_up(lm)

            # ----------------------------
            # COLOR SELECTION
            # ----------------------------
            if y_index < 60:
                if 0 < x_index < 100:
                    draw_color = (255,0,0)
                elif 100 < x_index < 200:
                    draw_color = (0,255,0)
                elif 200 < x_index < 300:
                    draw_color = (0,0,255)

            # ----------------------------
            # DRAW MODE (only index finger)
            # ----------------------------
            if fingers[0] and not fingers[1]:
                curr_x = prev_x + (x_index - prev_x)//smoothening
                curr_y = prev_y + (y_index - prev_y)//smoothening

                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = curr_x, curr_y

                cv2.line(canvas,
                         (prev_x, prev_y),
                         (curr_x, curr_y),
                         draw_color, 5)

                prev_x, prev_y = curr_x, curr_y

            # ----------------------------
            # ERASER MODE (index + middle)
            # ----------------------------
            elif fingers[0] and fingers[1]:
                cv2.circle(canvas,
                           (x_index, y_index),
                           20,
                           (0,0,0),
                           -1)
                prev_x, prev_y = 0,0

            # ----------------------------
            # CLEAR SCREEN (open palm)
            # ----------------------------
            elif fingers[0] and fingers[1] and fingers[2]:
                canvas = np.zeros((frame_height,
                                   frame_width,
                                   3),
                                   dtype=np.uint8)

            else:
                prev_x, prev_y = 0,0

            mp_draw.draw_landmarks(frame,
                                   hand,
                                   mp_hands.HAND_CONNECTIONS)

    # Merge canvas
    frame = cv2.add(frame, canvas)

    cv2.putText(frame,
                "Tony Stark Mode: Air Draw",
                (10, frame_height-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0,255,255),
                2)

    cv2.imshow("Tony Stark Air Drawing", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    if key == ord('c'):
        canvas = np.zeros((frame_height,
                           frame_width,
                           3),
                           dtype=np.uint8)

cap.release()
cv2.destroyAllWindows()
