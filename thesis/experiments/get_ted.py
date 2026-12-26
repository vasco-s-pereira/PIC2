"""Download the TED talks corpus of Qi et al. (2018) and keep the Portuguese-English pairs.

    python experiments/get_ted.py            # writes data/ted_pt/{train,dev,test}.{en,pt}

This is the corpus behind TensorFlow Datasets' ted_hrlr_translate/pt_to_en: about 51,000
training pairs, already tokenised and lowercased. The original link (phontron.com) no longer
serves the file, so it comes from the Internet Archive and is checked against the SHA-256 that
TensorFlow Datasets publishes for the original. Then train with
    python experiments/text_pilot.py --data data/ted_pt --splits train,dev,test --task pt ...
"""
import argparse
import hashlib
import io
import statistics
import tarfile
import time
import urllib.request
from pathlib import Path

URL = "https://web.archive.org/web/20240301220426id_/http://www.phontron.com/data/qi18naacl-dataset.tar.gz"
SIZE = 131005909
SHA256 = "216a86c3df4d4f522856fe9b920ff5be6b394d769cc88974ae8f9f5546953bbc"
ROOT = Path(__file__).resolve().parents[1]


def download(tries: int = 10) -> bytes:
    """Fetch the archive, resuming when the connection drops (the Internet Archive is slow)."""
    blob, shown = bytearray(), 0
    for _ in range(tries):
        req = urllib.request.Request(URL, headers={"Range": f"bytes={len(blob)}-"} if blob else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if blob and r.status != 206:   # the server ignored the range: start again
                    blob, shown = bytearray(), 0
                while chunk := r.read1(1 << 20):
                    blob += chunk
                    if len(blob) - shown >= 10e6:
                        shown = len(blob)
                        print(f"  {shown / 1e6:.0f} of {SIZE / 1e6:.0f} MB", flush=True)
        except OSError as e:
            print(f"  connection lost ({e})", flush=True)
        if len(blob) >= SIZE:
            break
        print(f"  resuming at {len(blob) / 1e6:.0f} MB", flush=True)
        time.sleep(5)
    return bytes(blob)


def verify(blob: bytes):
    if hashlib.sha256(blob).hexdigest() != SHA256:
        raise SystemExit(f"wrong or incomplete archive ({len(blob)} bytes, starts with {blob[:15]!r}); "
                         "nothing was extracted, try again")


def extract(blob: bytes, out: Path, pair: str = "pt_to_en") -> dict:
    """Copy <pair>/{en,pt}.{train,dev,test} out as {train,dev,test}.{en,pt}; return line counts."""
    out.mkdir(parents=True, exist_ok=True)
    wanted = {f"/{pair}/{l}.{s}": f"{s}.{l}" for s in ("train", "dev", "test") for l in ("en", "pt")}
    found = {}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for m in tar.getmembers():
            key = next((k for k in wanted if f"/{m.name}".endswith(k)), None)
            if key and m.isfile():
                text = tar.extractfile(m).read().decode("utf8")
                (out / wanted[key]).write_text(text, encoding="utf8")
                found[wanted[key]] = text.count("\n")
    missing = sorted(set(wanted.values()) - set(found))
    if missing:
        raise SystemExit(f"not in the archive: {missing}")
    return found


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "data" / "ted_pt"))
    p.add_argument("--archive", help="use this copy of qi18naacl-dataset.tar.gz instead of downloading")
    a = p.parse_args()
    out = Path(a.out)
    if a.archive:
        blob = Path(a.archive).read_bytes()
    else:
        print("downloading", URL, flush=True)
        blob = download()
    verify(blob)
    counts = extract(blob, out)
    for name in sorted(counts):
        print(f"  {name}: {counts[name]} lines")
    words = [len(l.split()) for l in (out / "train.en").read_text(encoding="utf8").splitlines()]
    short = sum(6 <= w <= 20 for w in words) / len(words)
    print(f"English training sentences: median {statistics.median(words)} words; "
          f"{short:.0%} have 6 to 20 words. text_pilot keeps pairs of 6 to --max_len subwords.")


if __name__ == "__main__":
    main()
