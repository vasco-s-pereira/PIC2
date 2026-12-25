"""Download the TED talks corpus of Qi et al. (2018) and keep the Portuguese-English pairs.

    python experiments/get_ted.py            # writes data/ted_pt/{train,dev,test}.{en,pt}

This is the corpus behind TensorFlow Datasets' ted_hrlr_translate/pt_to_en: about 51,000
training pairs, already tokenised and lowercased. Then train with
    python experiments/text_pilot.py --data data/ted_pt --splits train,dev,test --task pt ...
"""
import argparse
import io
import statistics
import tarfile
import urllib.request
from pathlib import Path

URL = "http://www.phontron.com/data/qi18naacl-dataset.tar.gz"
ROOT = Path(__file__).resolve().parents[1]


def extract(blob: bytes, out: Path, pair: str = "pt_to_en") -> dict:
    """Copy <pair>/{train,dev,test}.{en,pt} out of the archive; return line counts."""
    out.mkdir(parents=True, exist_ok=True)
    wanted = {f"{pair}/{s}.{l}": f"{s}.{l}" for s in ("train", "dev", "test") for l in ("en", "pt")}
    found = {}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for m in tar.getmembers():
            key = next((k for k in wanted if m.name.endswith(k)), None)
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
    a = p.parse_args()
    out = Path(a.out)
    print("downloading", URL, flush=True)
    counts = extract(urllib.request.urlopen(URL, timeout=600).read(), out)
    for name in sorted(counts):
        print(f"  {name}: {counts[name]} lines")
    words = [len(l.split()) for l in (out / "train.en").read_text(encoding="utf8").splitlines()]
    short = sum(6 <= w <= 20 for w in words) / len(words)
    print(f"English training sentences: median {statistics.median(words)} words; "
          f"{short:.0%} have 6 to 20 words. text_pilot keeps pairs of 6 to --max_len subwords.")


if __name__ == "__main__":
    main()
