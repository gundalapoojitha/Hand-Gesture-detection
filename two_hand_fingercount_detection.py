import cv2
import mediapipe
import time
ctime = 0
ptime = 0
cap = cv2.VideoCapture(0)
medhands = mediapipe.solutions.hands
hands = medhands.Hands(max_num_hands=2, min_detection_confidence=0.7)  
draw = mediapipe.solutions.drawing_utils
# List of the tip landmarks for each finger
tip_ids = [4, 8, 12, 16, 20]

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)  # Flip image to avoid mirrored gestures
    imgrgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = hands.process(imgrgb)
    
    total_fingers = 0  # To store the overall count of fingers
    
    if res.multi_hand_landmarks and res.multi_handedness:
        for handlms, handtype in zip(res.multi_hand_landmarks, res.multi_handedness):
            lmlist = []
            for id, lm in enumerate(handlms.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmlist.append([id, cx, cy])

            if len(lmlist) == 21:  
                fingers = []
                if handtype.classification[0].label == 'Left':
                    hand_side = "Left Hand"
                    text_color = (0, 0, 255)  
                    if lmlist[tip_ids[0]][1] > lmlist[tip_ids[0] - 1][1]:  
                        fingers.append(1)
                    else:
                        fingers.append(0)
                else:
                    hand_side = "Right Hand"
                    text_color = (255, 0, 0)  
                    if lmlist[tip_ids[0]][1] < lmlist[tip_ids[0] - 1][1]:  # Thumb is open (leftward in right hand)
                        fingers.append(1)
                    else:
                        fingers.append(0)
                for i in range(1, 5):
                    # Check if the tip of the finger is above (y-coord smaller) than the middle joint
                    if lmlist[tip_ids[i]][2] < lmlist[tip_ids[i] - 2][2]:  # Finger is open
                        fingers.append(1)
                    else:  # Finger is closed
                        fingers.append(0)

                # Count the number of open fingers
                total_fingers += fingers.count(1)
                cv2.putText(img, f'{hand_side}: {str(fingers.count(1))}', (lmlist[0][1] - 50, lmlist[0][2] - 30),
                            cv2.FONT_HERSHEY_PLAIN, 2, text_color, 3)

            # Draw landmarks and connections
            draw.draw_landmarks(img, handlms, medhands.HAND_CONNECTIONS,
                                draw.DrawingSpec(color=(0, 255, 204), thickness=2, circle_radius=2),
                                draw.DrawingSpec(color=(0, 0, 0), thickness=2, circle_radius=3))

    # Display total finger count for both hands
    cv2.putText(img, f'Total Fingers: {total_fingers}', (25, 200), cv2.FONT_HERSHEY_PLAIN, 4, (0, 255, 0), 4)
    
    # FPS Counter
    ctime = time.time()
    fps = 1 / (ctime - ptime)
    ptime = ctime
    
    # Display FPS
    cv2.putText(img, f'FPS: {str(int(fps))}', (10, 30), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)
    
    # Show the image
    cv2.imshow("Two-Hand Gesture Detection", img)

    # Press 'q' to quit
    if cv2.waitKey(1) == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()