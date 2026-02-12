import cv2
import mediapipe as mp
import pyautogui
import math
import time

pyautogui.FAILSAFE = False

screen_width, screen_height = pyautogui.size()

prev_x, prev_y = 0, 0
smoothening = 5

click_threshold = 30
click_delay = 0.3
last_click_time = 0

prev_scroll_y = 0

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            h, w, c = img.shape

            # Get landmarks
            index_tip = hand_landmarks.landmark[8]
            middle_tip = hand_landmarks.landmark[12]
            thumb_tip = hand_landmarks.landmark[4]

            x1 = int(index_tip.x * w)
            y1 = int(index_tip.y * h)

            x2 = int(thumb_tip.x * w)
            y2 = int(thumb_tip.y * h)

            x3 = int(middle_tip.x * w)
            y3 = int(middle_tip.y * h)

            # Draw circles
            cv2.circle(img, (x1, y1), 8, (0, 255, 0), cv2.FILLED)
            cv2.circle(img, (x2, y2), 8, (255, 0, 0), cv2.FILLED)
            cv2.circle(img, (x3, y3), 8, (0, 255, 255), cv2.FILLED)

            # ----------------- MOUSE MOVE -----------------
            screen_x = int(index_tip.x * screen_width)
            screen_y = int(index_tip.y * screen_height)

            curr_x = prev_x + (screen_x - prev_x) / smoothening
            curr_y = prev_y + (screen_y - prev_y) / smoothening

            pyautogui.moveTo(curr_x, curr_y)
            prev_x, prev_y = curr_x, curr_y

            # ----------------- CLICK -----------------
            distance = math.hypot(x2 - x1, y2 - y1)

            if distance < click_threshold:
                current_time = time.time()
                if current_time - last_click_time > click_delay:
                    pyautogui.click()
                    last_click_time = current_time
                    cv2.putText(img, "CLICK", (50, 100),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1, (0, 0, 255), 3)

            # ----------------- SCROLL -----------------
            # If index and middle fingers are close horizontally
            scroll_distance = math.hypot(x3 - x1, y3 - y1)

            if scroll_distance < 40:
                if prev_scroll_y != 0:
                    scroll_amount = y3 - prev_scroll_y

                    if abs(scroll_amount) > 5:
                        pyautogui.scroll(-scroll_amount * 5)

                prev_scroll_y = y3
                cv2.putText(img, "SCROLL MODE", (50, 150),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1, (255, 0, 255), 3)
            else:
                prev_scroll_y = 0

            mp_draw.draw_landmarks(
                img,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    cv2.imshow("Gesture Mouse", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
