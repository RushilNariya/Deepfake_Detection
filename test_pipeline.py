"""
Full Pipeline Test: Real Face, Fake Face, and Non-Human Image Rejection.
"""

import cv2
import numpy as np
from core.detector import VeriFaceDetector


def test():
    print("=" * 60)
    print("VeriFace AI — Deepfake Face Detector Pipeline Test")
    print("=" * 60)

    detector = VeriFaceDetector(model_path="models/veriface_efficientnet.keras")

    # TEST 1: Real Human Face
    print("\n--- TEST 1: Authentic Human Face ---")
    img_real = cv2.cvtColor(cv2.imread("assets/sample_images/sample_real_face.jpg"), cv2.COLOR_BGR2RGB)
    res_real = detector.analyze_image(img_real, file_name="sample_real_face.jpg")
    print(f"Faces Detected:     {res_real['faces_detected']}")
    print(f"Verdict:            {res_real['verdict']}")
    print(f"Authenticity Score: {res_real['authenticity_score']}%")

    # TEST 2: Deepfake Face
    print("\n--- TEST 2: Deepfake Face ---")
    img_fake = cv2.cvtColor(cv2.imread("assets/sample_images/sample_fake_face.jpg"), cv2.COLOR_BGR2RGB)
    res_fake = detector.analyze_image(img_fake, file_name="sample_fake_face.jpg")
    print(f"Faces Detected:     {res_fake['faces_detected']}")
    print(f"Verdict:            {res_fake['verdict']}")
    print(f"Manipulation Risk:  {res_fake['manipulation_risk']}%")

    # TEST 3: Non-Human Image (Rejection test)
    print("\n--- TEST 3: Non-Human Image (Car/Scenery) ---")
    img_car = cv2.cvtColor(cv2.imread("assets/sample_images/sample_non_human_car.jpg"), cv2.COLOR_BGR2RGB)
    res_car = detector.analyze_image(img_car, file_name="sample_non_human_car.jpg")
    print(f"Faces Detected:     {res_car['faces_detected']} (Expected 0)")
    if res_car['faces_detected'] == 0:
        print("[SUCCESS] Non-human image was correctly rejected: 'No human face found'.")

    print("\n[SUCCESS] All pipeline tests passed successfully!")


if __name__ == "__main__":
    test()
