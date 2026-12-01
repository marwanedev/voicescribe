r"""
Phase 2 — Real Human Speech Dataset Indexer (`scripts/build_real_dataset.py`)
Run with:
    .\.venv\Scripts\python.exe scripts/build_real_dataset.py

Indexes the 179 real human speech recordings downloaded from Google Drive:
- `data/real_raw/eng/`: 100 English clips (`rec.01`..`rec.100`) + `100-sentences-eng.txt`
- `data/real_raw/fr/` :  79 French clips (`rec.01`..`rec.79`) + `79-sentences-fr.txt`

Writes `data/metadata.csv` with an 80/20 stratified train/test split:
- `train`: 143 clips (80 English + 63 French)
- `test` :  36 clips (20 English + 16 French)
"""

import csv
import re
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_utils import SAMPLE_RATE, get_audio_stats, load_and_preprocess_audio

REAL_RAW_DIR = PROJECT_ROOT / "data" / "real_raw"
METADATA_CSV = PROJECT_ROOT / "data" / "metadata.csv"


def parse_numbered_sentences(txt_path: Path) -> Dict[int, str]:
    """Parse lines formatted as `1.\tSentence text...` into `{1: 'Sentence text...'}`."""
    sentences: Dict[int, str] = {}
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        m = re.match(r"^(\d+)\.\s*(.+)$", stripped)
        if not m:
            raise ValueError(f"Unexpected sentence line format in {txt_path}: {stripped!r}")
        sentences[int(m.group(1))] = m.group(2).strip()
    return sentences


def collect_language_records(
    sub_dir: str,
    txt_filename: str,
    lang_code: str,
    lang_name: str,
    label: int,
    train_count: int,
) -> List[dict]:
    folder = REAL_RAW_DIR / sub_dir
    sentences = parse_numbered_sentences(folder / txt_filename)

    wav_by_num: Dict[int, Path] = {}
    for wav_path in folder.glob("*.wav"):
        m = re.search(r"rec\.(\d+)\.", wav_path.name)
        if m:
            wav_by_num[int(m.group(1))] = wav_path

    records: List[dict] = []
    for idx in sorted(sentences.keys()):
        if idx not in wav_by_num:
            raise FileNotFoundError(f"Missing WAV recording #{idx} in {folder}")
        wav_path = wav_by_num[idx]
        rel_path = wav_path.relative_to(PROJECT_ROOT).as_posix()
        split = "train" if len(records) < train_count else "test"
        records.append(
            {
                "clip_id": f"{lang_code}_{idx:03d}",
                "file_path": rel_path,
                "abs_path": wav_path,
                "language": lang_code,
                "language_name": lang_name,
                "label": label,
                "split": split,
                "source": "Human Recording (16 kHz Mono WAV)",
                "transcript": sentences[idx],
            }
        )
    return records


def main() -> None:
    if not REAL_RAW_DIR.exists():
        raise FileNotFoundError(f"Real dataset directory not found: {REAL_RAW_DIR}")

    en_records = collect_language_records(
        sub_dir="eng",
        txt_filename="100-sentences-eng.txt",
        lang_code="en",
        lang_name="English",
        label=0,
        train_count=80,
    )
    fr_records = collect_language_records(
        sub_dir="fr",
        txt_filename="79-sentences-fr.txt",
        lang_code="fr",
        lang_name="French",
        label=1,
        train_count=63,
    )

    all_records = en_records + fr_records
    print(f"Indexing {len(all_records)} real human speech clips ({len(en_records)} EN + {len(fr_records)} FR)...")

    METADATA_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "clip_id",
        "file_path",
        "language",
        "language_name",
        "label",
        "split",
        "source",
        "duration_sec",
        "word_count",
        "char_count",
        "speaking_rate_wps",
        "rms_energy",
        "peak_amplitude",
        "transcript",
    ]

    with METADATA_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in all_records:
            waveform = load_and_preprocess_audio(rec["abs_path"], target_sr=SAMPLE_RATE)
            stats = get_audio_stats(waveform, sr=SAMPLE_RATE)
            word_count = len(rec["transcript"].split())
            char_count = len(rec["transcript"])
            dur = max(stats["duration_sec"], 0.1)
            wps = round(word_count / dur, 3)

            writer.writerow(
                {
                    "clip_id": rec["clip_id"],
                    "file_path": rec["file_path"],
                    "language": rec["language"],
                    "language_name": rec["language_name"],
                    "label": rec["label"],
                    "split": rec["split"],
                    "source": rec["source"],
                    "duration_sec": stats["duration_sec"],
                    "word_count": word_count,
                    "char_count": char_count,
                    "speaking_rate_wps": wps,
                    "rms_energy": stats["rms_energy"],
                    "peak_amplitude": stats["peak_amplitude"],
                    "transcript": rec["transcript"],
                }
            )

    print(f"SUCCESS: Indexed {len(all_records)} real clips into {METADATA_CSV.relative_to(PROJECT_ROOT)}!")


if __name__ == "__main__":
    main()
