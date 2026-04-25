import cv2
from cvzone.HandTrackingModule import HandDetector
import time

# Initialize the camera with high resolution balanced for real-time performance
webcam = cv2.VideoCapture(0)
webcam.set(3, 1280)
webcam.set(4, 720)

# Set 80% detection confidence to ensure shadows don't confuse the AI
detector = HandDetector(detectionCon=0.8, maxHands=1) 
prev_time = 0 

while True:
    success, frame = webcam.read()
    if not success: break

    # Locate the hand and automatically draw the landmark skeleton
    hands, frame = detector.findHands(frame, draw=True)

    if hands:
        main_hand = hands[0]
        # 'fingers' returns a list of 1s and 0s (e.g., [1, 1, 0, 0, 0] means 2 fingers)
        fingers = detector.fingersUp(main_hand)
        finger_count = fingers.count(1)

        # Draw the information box and the large number for the detected fingers
        cv2.rectangle(frame, (20, 255), (170, 425), (0, 255, 0), cv2.FILLED)
        cv2.putText(frame, str(finger_count), (45, 395), cv2.FONT_HERSHEY_PLAIN, 10, (255, 0, 0), 25)
        cv2.putText(frame, "FINGERS", (30, 420), cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 255), 2)

    # Calculate FPS to verify the processing speed in real-time
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time
    cv2.putText(frame, f'FPS: {int(fps)}', (20, 50), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

    # Main display window
    cv2.imshow("Giovanni's AI Vision System", frame)

    # Stop the program if any key is pressed
    if cv2.waitKey(1) != -1:
        break

webcam.release()
cv2.destroyAllWindows()
