import cv2
import numpy as np

class Detection:
    def __init__(self, height = 700):
        self.height = height
    def resize_image(self, image):
        scale = self.height / image.shape[0]
        small = cv2.resize(image, None, fx=scale, fy=scale)
        return small, scale


    def removing_background(self, image):
        mask = np.zeros(image.shape[:2], np.uint8)

        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)

        rect = (50, 50, image.shape[1] - 70, image.shape[0] - 70)

        cv2.grabCut(image, mask, rect, bgdModel, fgdModel, 10, cv2.GC_INIT_WITH_RECT)

        mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')

        image = image * mask2[:, :, np.newaxis]
        return image

    def finding_edges(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (11, 11), 0)

        canny = cv2.Canny(gray, 0, 200)
        dilated = cv2.dilate(canny, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        # Find contours
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)


        for c in sorted(contours, key=cv2.contourArea, reverse=True):
            # Approximate the contour
            epsilon = 0.02 * cv2.arcLength(c, True)
            corners = cv2.approxPolyDP(c, epsilon, True)
            if len(corners) == 4:
                break
        else:
            return None

        return corners

    def order_points(self, pts):
        rect = np.zeros((4, 2), dtype='float32')
        pts = np.array(pts).reshape(4, 2)
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        return rect

    def flatten(self, image, pts):
        tl, tr, br, bl = pts
        width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
        height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))

        target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype='float32')

        matrix = cv2.getPerspectiveTransform(pts, target)
        return cv2.warpPerspective(image, matrix, (width, height))
    
    def scan(self, image):
        small, scale = self.resize_image(image)
        no_bg = self.removing_background(small)
        corners = self.finding_edges(no_bg)
        if corners is None:
            return image
        corners = self.order_points(corners / scale)
        return self.flatten(image, corners)


