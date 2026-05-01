import unittest

import numpy as np

from workroomface.face_service import FaceRecognitionService


class FaceServiceTests(unittest.TestCase):
    def test_compute_similarity_handles_normalized_vectors(self):
        one = np.array([1.0, 0.0], dtype=np.float32)
        same = np.array([1.0, 0.0], dtype=np.float32)
        different = np.array([0.0, 1.0], dtype=np.float32)

        self.assertAlmostEqual(FaceRecognitionService.compute_similarity(one, same), 1.0)
        self.assertAlmostEqual(FaceRecognitionService.compute_similarity(one, different), 0.0)

    def test_compute_similarity_handles_zero_vector(self):
        zero = np.array([0.0, 0.0], dtype=np.float32)
        one = np.array([1.0, 0.0], dtype=np.float32)

        self.assertEqual(FaceRecognitionService.compute_similarity(zero, one), 0.0)


if __name__ == "__main__":
    unittest.main()
