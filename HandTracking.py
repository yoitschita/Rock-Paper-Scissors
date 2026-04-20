import mediapipe as mp
import cv2 as cv
import numpy as np

mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_styles = mp.tasks.vision.drawing_styles

MARGIN = 10
FONT_SIZE = 1
FONT_THICKNESS = 1
HANDEDNESS_TEXT_COLOR = (0,0,0)

def main_call():
    gest_base_options = mp.tasks.BaseOptions(model_asset_path  = 'gesture_recognizer.task')
    hl_base_options = mp.tasks.BaseOptions(model_asset_path = 'hand_landmarker.task')
    hl_options = mp.tasks.vision.HandLandmarkerOptions(base_options=hl_base_options, num_hands=2)
    gest_options = mp.tasks.vision.GestureRecognizerOptions(base_options=gest_base_options, num_hands=2)
    #initializing the landmarker detector and gesture recognizer
    detector = mp.tasks.vision.HandLandmarker.create_from_options(hl_options)

    cam = cv.VideoCapture(0)
    print("Hello maybe work pls")

    with mp.tasks.vision.GestureRecognizer.create_from_options(gest_options) as recognizer:

        while True:
            ret, frame = cam.read()
            rgb_frame = cv.cvtColor(frame,cv.COLOR_BGR2RGB)
            mp_frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            gest_result = recognizer.recognize(image=mp_frame)

            annotated = draw_landmarks_on_image(mp_frame.numpy_view(),gest_result)

            print(gest_result.gestures)
            converted = cv.cvtColor(annotated, cv.COLOR_RGB2BGR)
            cv.imshow("Our Video", converted)
            if cv.waitKey(40) & 0xFF == ord('q'):
                cam.release()
                cv.destroyAllWindows()

def draw_landmarks_on_image(rgb_image, detection_result):
    hand_landmarks_list = detection_result.hand_landmarks
    handedness_list = detection_result.handedness
    annotated_image = np.copy(rgb_image)

    for i in range(len(hand_landmarks_list)):
        hand_landmarks = hand_landmarks_list[i]
        handedness = handedness_list[i]

        mp_drawing.draw_landmarks(
            annotated_image,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style()
        )

        h, w, _ = annotated_image.shape
        x_coord = [landmark.x for landmark in hand_landmarks]
        y_coord = [landmark.y for landmark in hand_landmarks]
        text_x = int(min(x_coord)* w)
        text_y = int(min(y_coord)*h) - MARGIN

        cv.putText(annotated_image, f"{handedness[0].category_name}",
                   (text_x, text_y),
                   cv.FONT_HERSHEY_SIMPLEX,
                   fontScale=2,
                   color=HANDEDNESS_TEXT_COLOR,
                   thickness=FONT_THICKNESS,
                   lineType=cv.LINE_AA)

    return annotated_image


main_call()