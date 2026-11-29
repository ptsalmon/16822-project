"""Fetch only the named frames from a remote FAU sequence zip, via HTTP range requests (no full download).
usage: python fetch_frames.py <zip url> <out dir> <file name> [<file name> ...]
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path


class HTTPRangeFile(io.RawIOBase):
    """read-only, seekable view of a remote file (server must answer Range requests with 206)"""

    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "python-urllib (research data fetch)"})
        self.size = int(urllib.request.urlopen(req).headers["Content-Length"])
        self.fetched = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}",
                                                        "User-Agent": "python-urllib (research data fetch)"})
        with urllib.request.urlopen(req) as r:
            if r.status != 206:
                raise IOError(f"server ignored the range request (HTTP {r.status})")
            data = r.read()
        self.pos += len(data)
        self.fetched += len(data)
        return data


def main(url, out, names):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    f = HTTPRangeFile(url)
    z = zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 20))
    index = {Path(i.filename).name: i for i in z.infolist() if not i.is_dir()}
    for n in names:
        info = index.get(n)
        if info is None:
            print(f"missing in zip: {n}")
            continue
        target = out / Path(n).name          # flat name only: never write outside `out`
        target.write_bytes(z.read(info))
        print(f"{n}: {info.file_size / 1e6:.1f} MB")
    print(f"downloaded {f.fetched / 1e6:.1f} MB of {f.size / 1e6:.0f} MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
