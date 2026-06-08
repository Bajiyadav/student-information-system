import cv2
import numpy as np

# -------- Generate Fingerprint --------
def generate_fingerprint(seed=None):
    if seed is not None:
        np.random.seed(seed)

    image = np.zeros((400, 400), dtype=np.uint8)
    center = (200, 200)

    for i in range(20, 180, 6):
        angle = np.random.randint(-10, 10)
        cv2.ellipse(image, center, (i, int(i * 0.6)), angle, 0, 360, 255, 1)

    noise = np.random.randint(0, 50, (400, 400), dtype=np.uint8)
    image = cv2.add(image, noise)
    image = cv2.GaussianBlur(image, (5, 5), 0)

    return image

# -------- Feature Extraction --------
def extract_features(image):
    orb = cv2.ORB_create()
    kp, des = orb.detectAndCompute(image, None)
    return kp, des

# -------- Matching --------
def match_fingerprints(des1, des2):
    if des1 is None or des2 is None:
        return 0, []

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    return len(matches), matches

# -------- Main --------
def main():
    # SAME fingerprint
    img1 = generate_fingerprint(seed=42)
    img2 = generate_fingerprint(seed=42)

    # DIFFERENT fingerprint
    img3 = generate_fingerprint()

    kp1, des1 = extract_features(img1)
    kp2, des2 = extract_features(img2)
    kp3, des3 = extract_features(img3)

    same_score, matches_same = match_fingerprints(des1, des2)
    diff_score, matches_diff = match_fingerprints(des1, des3)

    print("Same Fingerprint Matches:", same_score)
    print("Different Fingerprint Matches:", diff_score)

    same_img = cv2.drawMatches(img1, kp1, img2, kp2, matches_same[:20], None)
    diff_img = cv2.drawMatches(img1, kp1, img3, kp3, matches_diff[:20], None)

    cv2.imwrite("same.jpg", same_img)
    cv2.imwrite("different.jpg", diff_img)

    print("Images saved: same.jpg and different.jpg")

if __name__ == "__main__":
    main()