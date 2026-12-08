import cv2
import numpy as np

from stabilizer.render import _center_crop, warp_and_crop
from stabilizer.trajectory import similarity_matrices

WIDTH, HEIGHT = 320, 240


def textured_frame():
    rng = np.random.default_rng(5)
    noise = rng.integers(0, 256, (HEIGHT // 4, WIDTH // 4, 3), dtype=np.uint8)
    return cv2.resize(noise, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)


def sharpness(image):
    return cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


def test_single_pass_matches_the_two_pass_geometry():
    frame = cv2.GaussianBlur(textured_frame(), (0, 0), 4)          # smooth, so only geometry differs
    correction = similarity_matrices(np.array([[3.0, -2.0, 0.01, 0.005]]))[0]
    crop = _center_crop(WIDTH, HEIGHT, np.sqrt(0.9))
    one = warp_and_crop(frame, correction, crop).astype(float)
    two = warp_and_crop(frame, correction, crop, two_pass=True).astype(float)
    inner = (slice(8, -8), slice(8, -8))
    assert np.abs(one[inner] - two[inner]).mean() < 1.0


def test_single_pass_keeps_more_detail():
    frame = cv2.GaussianBlur(np.random.default_rng(6).integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8),
                             (0, 0), 0.8)                         # fine detail, like a real frame
    correction = similarity_matrices(np.array([[1.3, 0.7, 0.01, 0.0]]))[0]
    crop = _center_crop(WIDTH, HEIGHT, np.sqrt(0.9))
    assert sharpness(warp_and_crop(frame, correction, crop)) > 1.5 * sharpness(
        warp_and_crop(frame, correction, crop, two_pass=True))
