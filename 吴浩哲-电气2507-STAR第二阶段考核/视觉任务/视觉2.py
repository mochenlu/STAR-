import cv2
import numpy as np


def process_video(input_video_path, output_video_path=None):

    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        print(f"无法打开视频文件: {input_video_path}")
        return


    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')


    out = None
    if output_video_path:
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))


    lower_green = np.array([35, 50, 50])
    upper_green = np.array([77, 255, 255])

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break 


        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)


        mask = cv2.inRange(hsv, lower_green, upper_green)


        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


        green_only = cv2.bitwise_and(frame, frame, mask=mask)


        cv2.imshow('Original Frame', frame)
        cv2.imshow('Green Only', green_only)


        if out:
            out.write(green_only)


        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()



if __name__ == "__main__":
    input_video = "test_video.mp4"
    output_video = "green.mp4"
    process_video(input_video, output_video)