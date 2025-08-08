import cv2
import matplotlib.pyplot as plt

# Load the image
image_path = "moon images/SP_Mosaic.400m.grid1.png"
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

# Blur to reduce noise
blur = cv2.GaussianBlur(img, (5, 5), 0)

# Threshold to highlight craters
_, thresh = cv2.threshold(blur, 127, 255, cv2.THRESH_BINARY_INV)

# Find contours
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print(f"Total contours found: {len(contours)}")

# Convert to color image for drawing
img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

for cnt in contours:
    (x, y), radius = cv2.minEnclosingCircle(cnt)
    center = (int(x), int(y))
    radius = int(radius)

    # Draw crater outline in red
    cv2.circle(img_color, center, radius, (0, 0, 255), 2)

    # Draw center point in green
    cv2.circle(img_color, center, 2, (0, 255, 0), -1)

    # Label with coordinates
    cv2.putText(img_color, f"{center}", (center[0] + 5, center[1] - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

    print(f"Crater at: {center} with radius {radius}")

# Display
plt.figure(figsize=(10, 10))
plt.imshow(cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()


