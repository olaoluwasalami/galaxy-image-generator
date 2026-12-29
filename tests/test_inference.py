import unittest

import numpy as np
from inference import generate_galaxies, load_generator, resolve_seed


class GeneratorTests(unittest.TestCase):
    def test_signature(self):
        self.assertIn("dense_6_input", load_generator().structured_input_signature[1])
        self.assertIn("conv2d_transpose_15", load_generator().structured_outputs)

    def test_generation(self):
        images, seed = generate_galaxies(2, 42)
        self.assertEqual(seed, 42)
        self.assertEqual(len(images), 2)
        for image in images:
            self.assertEqual(image.size, (256, 256))
            self.assertEqual(image.mode, "RGB")
            self.assertGreater(np.asarray(image).std(), 0)
        self.assertFalse(np.array_equal(np.asarray(images[0]), np.asarray(images[1])))

    def test_seed_repeatability(self):
        a, _ = generate_galaxies(1, 123)
        b, _ = generate_galaxies(1, 123)
        np.testing.assert_allclose(np.asarray(a[0], dtype=np.int16),
                                   np.asarray(b[0], dtype=np.int16), atol=1, rtol=0)

    def test_validation(self):
        for count in (0, 5, 1.5):
            with self.assertRaises(ValueError):
                generate_galaxies(count, 42)
        for seed in (-1, 2**32, 1.5):
            with self.assertRaises(ValueError):
                resolve_seed(seed)


if __name__ == "__main__":
    unittest.main()
