import cv2
import numpy as np
from matplotlib import pyplot as plt

def line_to_general_form(x1, y1, x2, y2):
    a = y2 - y1
    b = x1 - x2
    c = x2*y1 - x1*y2
    return a, b, c

def point_to_segment(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    if dx == 0 and dy == 0:
        return np.hypot(px - x1, py - y1)
    t = ((px - x1) * dx + (py - y1) * dy) / (dx*dx + dy*dy)
    t = max(0, min(1, t))
    proj_x, proj_y = x1 + t * dx, y1 + t * dy
    return np.hypot(px - proj_x, py - proj_y)

def line_distance(line1, line2):
    x1, y1, x2, y2 = line1
    x3, y3, x4, y4 = line2
    return min(
        point_to_segment(x1, y1, x3, y3, x4, y4),
        point_to_segment(x2, y2, x3, y3, x4, y4),
        point_to_segment(x3, y3, x1, y1, x2, y2),
        point_to_segment(x4, y4, x1, y1, x2, y2)
    )

def are_lines_similar_general(line1, line2, tol=1e-6, max_dist=10):
    a1, b1, c1 = line_to_general_form(*line1)
    a2, b2, c2 = line_to_general_form(*line2)
    
    # normalize all coefficients
    norm1 = (a1**2 + b1**2 + c1**2)**0.5
    norm2 = (a2**2 + b2**2 + c2**2)**0.5

    a1, b1, c1 = a1/norm1, b1/norm1, c1/norm1
    a2, b2, c2 = a2/norm2, b2/norm2, c2/norm2

    # compare slope and position
    similar_orientation = abs(a1 - a2) < tol and abs(b1 - b2) < tol and abs(c1 - c2) < tol
    close_enough = line_distance(line1, line2) <= max_dist
    
    return similar_orientation and close_enough

def merge_lines(lines):
    merged = [False] * len(lines)
    final_lines = []

    for i, line1 in enumerate(lines[:, 0]):
        if merged[i]:
            continue

        x1_1, y1_1, x2_1, y2_1 = line1

        for j_offset, line2 in enumerate(lines[i+1:, 0]):
            j = i + 1 + j_offset  # actual index in the full array
            if merged[j]:
                continue

            if are_lines_similar_general(line1, line2, tol=0.01, max_dist=10):
                x1_2, y1_2, x2_2, y2_2 = line2
                line1 = (
                    min(x1_1, x2_1, x1_2, x2_2),
                    min(y1_1, y2_1, y1_2, y2_2),
                    max(x1_1, x2_1, x1_2, x2_2),
                    max(y1_1, y2_1, y1_2, y2_2)
                )
                merged[j] = True
                # update endpoints for further merges
                x1_1, y1_1, x2_1, y2_1 = line1

        final_lines.append(line1)

    return np.array(final_lines)

# --- Standard Hough (infinite lines) ---
# lines = cv2.HoughLines(edges, 1, np.pi/180, 150)
# if lines is not None:
#     for rho, theta in lines[:, 0]:
#         a = np.cos(theta)
#         b = np.sin(theta)
#         x0 = a * rho
#         y0 = b * rho
#         x1 = int(x0 + 1000 * (-b))
#         y1 = int(y0 + 1000 * (a))
#         x2 = int(x0 - 1000 * (-b))
#         y2 = int(y0 - 1000 * (a))
#         cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 1)  # green lines

def find_lines(image):
    image_scale = 1500 / image.shape[0]
    # Load image in grayscale
    image = cv2.resize(image, (int(image.shape[1] * image_scale), int(image.shape[0] * image_scale)))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # ret1, th1 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    blur = cv2.GaussianBlur(gray, (9, 9), 1)
    th2 = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 41, 20)
    # ret2, th2 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    edges = cv2.Canny(th2, 0, 255)

    # --- Probabilistic Hough (segments) ---
    lines = cv2.HoughLinesP(edges, 1, np.pi/180/2, 200, minLineLength=150, maxLineGap=30)
    lines = lines.astype(float)

    lines = merge_lines(lines)

    lines = lines.astype(int)
    for x1, y1, x2, y2 in lines:
        cv2.line(image, (x1, y1), (x2, y2), (0, 0, 255), 2)

    # Display result
    cv2.imwrite("threshold.png", th2)
    cv2.imwrite("lines.png", image)
    cv2.imwrite("edges.png", edges)
    # cv2.imwrite("closed.png", closed)


if __name__ == "__main__":
    img = cv2.imread("train/long1.png")
    find_lines(img)
