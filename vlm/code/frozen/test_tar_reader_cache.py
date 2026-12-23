import io
from pathlib import Path
import tarfile
import tempfile
import unittest

from tar_reader_cache import TarReaderCache


class TarCacheTest(unittest.TestCase):
    def test_reuse_eviction_and_process_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [str(Path(directory) / f"{i}.tar") for i in range(3)]
            for i, path in enumerate(paths):
                with tarfile.open(path, "w") as archive:
                    member = tarfile.TarInfo("image.bin")
                    member.size = 3
                    archive.addfile(member, io.BytesIO(bytes([i]) * 3))
            cache = TarReaderCache(2)
            try:
                first = cache(paths[0])
                self.assertIs(first, cache(paths[0]))
                with first.extractfile("image.bin") as handle:
                    self.assertEqual(handle.read(), b"\x00" * 3)
                second = cache(paths[1])
                cache(paths[0])
                cache(paths[2])
                self.assertTrue(second.closed)
                self.assertFalse(first.closed)
                cache.pid = -1
                reopened = cache(paths[0])
                self.assertTrue(first.closed)
                self.assertIsNot(first, reopened)
                self.assertEqual(len(cache.handles), 1)
            finally:
                cache.close()
            self.assertTrue(reopened.closed)


if __name__ == "__main__":
    unittest.main()
