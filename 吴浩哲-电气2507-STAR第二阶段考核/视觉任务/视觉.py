import cv2
import numpy as np


def detect_green_centers(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print(f"无法读取图片: {image_path}")
        return


    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)


    lower_green = np.array([35, 50, 50])
    upper_green = np.array([77, 255, 255])


    mask = cv2.inRange(hsv, lower_green, upper_green)


    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    centers = []

    for contour in contours:

        area = cv2.contourArea(contour)
        if area < 100:  # 可根据实际情况调整
            continue


        M = cv2.moments(contour)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            centers.append((cX, cY))

            cv2.circle(image, (cX, cY), 5, (0, 0, 255), -1)
            cv2.putText(image, f"({cX},{cY})", (cX - 50, cY - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    cv2.imshow("Original Image with Green Centers", image)
    cv2.imshow("Green Mask", mask)

    print("绿色色块重心坐标:")
    for i, (x, y) in enumerate(centers):
        print(f"色块 {i + 1}: ({x}, {y})")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    image_path = "test_image.jpg"
    detect_green_centers(image_path)
