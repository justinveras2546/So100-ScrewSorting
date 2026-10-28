import cv2
import numpy as np

from sorting.vision.recognition import ReferenceDB


def textured(rng, h, w):
    img = (rng.random((h // 8, w // 8)) * 255).astype(np.uint8)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)
    return cv2.GaussianBlur(img, (3, 3), 0)


def test_detect_warped_reference():
    rng = np.random.default_rng(0)
    ref = textured(rng, 160, 200)
    db = ReferenceDB()
    assert db.add("cube", ref) > 50
    db.add("other", textured(np.random.default_rng(1), 160, 200))

    scene = np.full((480, 640), 128, np.uint8)
    angle, center = 30.0, (320.0, 260.0)
    M = cv2.getRotationMatrix2D((100, 80), angle, 1.0)
    M[:, 2] += np.array(center) - [100, 80]
    warped = cv2.warpAffine(ref, M, (640, 480), borderValue=-1)
    mask = cv2.warpAffine(np.ones_like(ref), M, (640, 480)) > 0
    scene[mask] = warped[mask]

    found = db.detect(cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR))
    assert found and found[0].cls == "cube"
    np.testing.assert_allclose(found[0].center_px, center, atol=2.0)
    assert abs(found[0].yaw_deg - (-angle)) < 2.0  # rotation OpenCV anti-horaire = yaw image négatif
    assert all(m.cls != "other" for m in found)
