import cv2
import numpy as np
import os

os.makedirs("references", exist_ok=True)

# Generate seeds
colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]
names = ["seed_a.jpg", "seed_b.jpg", "seed_c.jpg"]

for name, color in zip(names, colors):
    # Using distinct patterns instead of pure noise/circles to help features
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (108, 108), color, -1)
    cv2.circle(img, (64, 64), 20, (255, 255, 255), -1)
    # Add some noise to create features
    noise = np.random.randint(0, 50, (128, 128, 3), dtype=np.uint8)
    img = cv2.add(img, noise)
    cv2.imwrite(os.path.join("references", name), img)

os.makedirs("input", exist_ok=True)
out = cv2.VideoWriter('input/test_video.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 10, (1280, 720))
for i in range(20):
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Add noise to frame
    noise = np.random.randint(0, 30, (720, 1280, 3), dtype=np.uint8)
    frame = cv2.add(frame, noise)
    
    # Insert seeds into frame
    for j, color in enumerate(colors):
        x = 100 + i*10 + j*300
        y = 100 + i*5
        
        # Draw the same pattern
        cv2.rectangle(frame, (x+20, y+20), (x+108, y+108), color, -1)
        cv2.circle(frame, (x+64, y+64), 20, (255, 255, 255), -1)
        
    out.write(frame)
out.release()
print("Created references and test_video.mp4")
