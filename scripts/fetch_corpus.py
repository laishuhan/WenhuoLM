"""Download and prepare the Chinese Song-ci (宋词) corpus.

Source: https://github.com/chinese-poetry/chinese-poetry (MIT licensed repo;
the classical texts themselves are public domain).
Data: 21,330 Song-dynasty ci poems (~2.0M chars, simplified Chinese).

Usage:
    python3 scripts/fetch_corpus.py --out data/corpus.txt --vocab-limit 2500

The script keeps the `vocab_limit` most frequent characters (plus the
placeholder `□` for anything rarer, ~98.4% coverage at 2500) so the
character-level vocabulary stays small enough for CPU pretraining.
"""
import argparse
import collections
import glob
import json
import os
import urllib.parse
import urllib.request

BASE = "https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/master/宋词/"
FILES = [f"ci.song.{i * 1000}.json" for i in range(22)] + ["宋词三百首.json"]
UNK = "□"


def download(raw_dir):
    os.makedirs(raw_dir, exist_ok=True)
    for name in FILES:
        dest = os.path.join(raw_dir, name)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            continue
        url = BASE + urllib.parse.quote(name)
        print("downloading", name)
        urllib.request.urlretrieve(url, dest)


def load_poems(raw_dir):
    poems = []
    seen = set()
    for path in sorted(glob.glob(os.path.join(raw_dir, "*.json"))):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:  # skip malformed file
            print(f"skip {path}: {e}")
            continue
        if isinstance(data, dict):
            data = data.get("content") or data.get("data") or []
        for item in data:
            if not isinstance(item, dict) or "paragraphs" not in item:
                continue
            paragraphs = [p.strip() for p in item["paragraphs"] if p and p.strip()]
            if not paragraphs:
                continue
            rhythmic = (item.get("rhythmic") or "").strip()
            body = "\n".join(paragraphs)
            key = (rhythmic, body)
            if key in seen:
                continue
            seen.add(key)
            poems.append((rhythmic, body))
    return poems


def build_text(poems, vocab_limit):
    if vocab_limit:
        joined = "\n".join(b for _, b in poems)
        counts = collections.Counter(joined)
        keep = {c for c, _ in counts.most_common(vocab_limit)}
        keep.add(UNK)
    else:
        keep = None

    def clean(s):
        if keep is None:
            return s
        return "".join(c if c in keep else UNK for c in s)

    chunks = []
    for rhythmic, body in poems:
        head = f"《{clean(rhythmic)}》" if rhythmic else ""
        chunks.append((head + "\n" + clean(body)).strip())
    return "\n\n".join(chunks) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw_songci")
    ap.add_argument("--out", default="data/corpus.txt")
    ap.add_argument("--vocab-limit", type=int, default=2500,
                    help="keep top-N characters, map the rest to □ (0 = all)")
    args = ap.parse_args()

    download(args.raw_dir)
    poems = load_poems(args.raw_dir)
    text = build_text(poems, args.vocab_limit)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    vocab = len(set(text))
    print(f"poems: {len(poems):,}, chars: {len(text):,}, "
          f"vocab: {vocab}, written to {args.out}")


if __name__ == "__main__":
    main()
