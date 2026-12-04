"""
Generates demo images for testing: Authentic Face, Deepfake Face, and Non-Human Image (for rejection test).
"""

import os
import cv2
import numpy as np


def generate_samples(output_dir: str = "assets/sample_images"):
    os.makedirs(output_dir, exist_ok=True)

    # 1. Authentic Human Portrait
    img_real = np.ones((500, 500, 3), dtype=np.uint8) * 30
    for y in range(500):
        img_real[y, :] = (int(30 + y*0.1), int(40 + y*0.08), int(60 + y*0.05))
    
    cv2.ellipse(img_real, (250, 240), (120, 160), 0, 0, 360, (190, 150, 120), -1)
    cv2.ellipse(img_real, (250, 160), (130, 90), 0, 180, 360, (30, 20, 15), -1)
    # Eyes
    cv2.ellipse(img_real, (200, 210), (22, 12), 0, 0, 360, (240, 240, 240), -1)
    cv2.circle(img_real, (200, 210), 9, (45, 30, 20), -1)
    cv2.circle(img_real, (197, 207), 3, (255, 255, 255), -1)
    cv2.ellipse(img_real, (300, 210), (22, 12), 0, 0, 360, (240, 240, 240), -1)
    cv2.circle(img_real, (300, 210), 9, (45, 30, 20), -1)
    cv2.circle(img_real, (297, 207), 3, (255, 255, 255), -1)
    # Nose & Mouth
    cv2.line(img_real, (250, 210), (245, 260), (160, 120, 90), 2)
    cv2.ellipse(img_real, (250, 290), (35, 14), 0, 0, 180, (160, 70, 70), -1)
    noise = np.random.normal(0, 4, img_real.shape).astype(np.int16)
    img_real = np.clip(img_real.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_dir, "sample_real_face.jpg"), cv2.cvtColor(img_real, cv2.COLOR_RGB2BGR))

    # 2. Deepfake / Synthetic Face
    img_fake = img_real.copy()
    face_roi = img_fake[170:340, 160:340].copy()
    face_roi = cv2.GaussianBlur(face_roi, (15, 15), 0)
    hsv_roi = cv2.cvtColor(face_roi, cv2.COLOR_RGB2HSV)
    hsv_roi[:, :, 0] = (hsv_roi[:, :, 0].astype(int) + 18) % 180
    face_roi = cv2.cvtColor(hsv_roi, cv2.COLOR_HSV2RGB)
    img_fake[170:340, 160:340] = face_roi
    cv2.ellipse(img_fake, (250, 255), (90, 100), 0, 0, 360, (120, 90, 80), 1)
    cv2.imwrite(os.path.join(output_dir, "sample_fake_face.jpg"), cv2.cvtColor(img_fake, cv2.COLOR_RGB2BGR))

    # 3. Non-Human Object (Car / Landscape scenery) -> SHOULD BE REJECTED
    img_non_human = np.zeros((500, 500, 3), dtype=np.uint8)
    # Blue sky & green grass
    img_non_human[:250, :] = (135, 206, 235)  # Sky
    img_non_human[250:, :] = (34, 139, 34)    # Grass
    # Car body (Blue rectangle + wheels)
    cv2.rectangle(img_non_human, (150, 280), (350, 350), (200, 30, 30), -1)
    cv2.rectangle(img_non_human, (180, 240), (320, 280), (180, 20, 20), -1)
    cv2.circle(img_non_human, (190, 350), 25, (20, 20, 20), -1)
    cv2.circle(img_non_human, (310, 350), 25, (20, 20, 20), -1)
    cv2.imwrite(os.path.join(output_dir, "sample_non_human_car.jpg"), cv2.cvtColor(img_non_human, cv2.COLOR_RGB2BGR))

    print(f"[VeriFace] Sample images created in: {output_dir}")


if __name__ == "__main__":
    generate_samples()
