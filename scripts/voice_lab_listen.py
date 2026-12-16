"""Optional offline lexical/voice diagnostics. Run inside an existing speech environment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import unicodedata
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""


def words(text):
    return re.findall(
        r"[a-z0-9]+",
        unicodedata.normalize("NFD", text.casefold()).encode("ascii", "ignore").decode(),
    )


def errors(ref, hyp):
    row = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        new = [i]
        for j, b in enumerate(hyp, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (a != b)))
        row = new
    return row[-1]


def score(report, whisper, encoder):
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly

    for case in report:
        for key, trial in case["trials"].items():
            ref = words(trial.get("expected", case["original"]))
            p = Path(trial["path"])
            if hashlib.sha256(p.read_bytes()).hexdigest() != trial["sha256"]:
                raise ValueError("El audio ya no coincide con la prueba")
            x, rate = sf.read(p)
            if rate != 48000 or x.ndim != 1:
                raise ValueError("Se esperaba un máster mono de 48 kHz")
            y = resample_poly(x, 1, 3).astype("float32")
            segments, _ = whisper.transcribe(
                y, language="es", beam_size=3, condition_on_previous_text=False, temperature=0
            )
            text = " ".join(s.text.strip() for s in segments)
            with torch.inference_mode():
                vector = encoder.encode_batch(torch.from_numpy(y)[None, :]).flatten()
                if key == "A":
                    anchor = vector
                similarity = float(torch.cosine_similarity(anchor, vector, dim=0))
            print(case["role"], key, flush=True)
            yield dict(
                role=case["role"],
                key=key,
                words=len(ref),
                errors=errors(ref, words(text)),
                cosine=similarity,
                transcript=text,
                sha256=trial["sha256"],
            )


def main():
    import torch
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download
    from speechbrain.inference.speaker import EncoderClassifier

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    whisper = WhisperModel(
        "small", device="cpu", compute_type="int8", cpu_threads=3, local_files_only=True
    )
    local = snapshot_download("speechbrain/spkrec-ecapa-voxceleb", local_files_only=True)
    with tempfile.TemporaryDirectory() as tmp:
        encoder = EncoderClassifier.from_hparams(
            source=local,
            savedir=tmp,
            overrides={"pretrained_path": local},
            run_opts={"device": "cpu"},
        )
        rows = list(score(json.loads(args.report.read_text()), whisper, encoder))
    out = args.report.with_name(args.report.stem + "-scores.json")
    with tempfile.NamedTemporaryFile(mode="w", dir=out.parent, delete=False) as stream:
        json.dump(rows, stream, indent=2, ensure_ascii=False)
    os.replace(stream.name, out)


if __name__ == "__main__":
    main()
