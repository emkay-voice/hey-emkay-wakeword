"""A release's hey_emkay ONNX model as the tflite and .json Linux Voice
Assistant's openWakeWord takes (emkay-voice/hey-emkay-wakeword#1), for
Emkay Assist (emkay-voice/emkay-bootable#7).

    python tools/to_tflite.py out/hey_emkay_v0.1.onnx

writes out/hey_emkay_v0.1.tflite and out/hey_emkay_v0.1.json, and stops if
the tflite doesn't do what the ONNX does:
- the input stays [1, 16, 96] (onnx2tf turns it round unless told not to),
- on 3000 inputs, the two scores differ by less than 1e-4 and land on the
  same side of the threshold,
- pyopen-wakeword (what LVA runs it with) loads it and scores audio as the
  ONNX scores the same embeddings.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

THRESHOLD = 0.8          # where the README says to start
TOLERANCE = 1e-4


def convert(src: Path, dst: Path) -> None:
    """onnx2tf, with the input renamed (its name has a ':' the flag can't take)
    and kept as [1, 16, 96]."""
    m = onnx.load(src)
    old = m.graph.input[0].name
    for n in m.graph.node:
        n.input[:] = ["input" if x == old else x for x in n.input]
    m.graph.input[0].name = "input"
    with tempfile.TemporaryDirectory() as tmp:
        renamed = Path(tmp) / "model.onnx"
        onnx.save(m, renamed)
        subprocess.run(["onnx2tf", "-i", str(renamed), "-o", tmp, "-kat", "input"],
                       check=True, stdout=subprocess.DEVNULL)
        dst.write_bytes((Path(tmp) / "model_float32.tflite").read_bytes())


def check(onnx_path: Path, tflite: Path) -> None:
    from ai_edge_litert.interpreter import Interpreter

    s = ort.InferenceSession(str(onnx_path))
    name = s.get_inputs()[0].name
    it = Interpreter(model_path=str(tflite))
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    assert list(i["shape"]) == [1, 16, 96], f"tflite input is {list(i['shape'])}, not [1, 16, 96]"

    rng = np.random.default_rng(0)
    worst, above, same = 0.0, 0, 0
    for _ in range(3000):
        x = (rng.normal(0, 1, (1, 16, 96)) * rng.choice([0.3, 1, 3, 10])).astype(np.float32)
        a = s.run(None, {name: x})[0].item()
        it.set_tensor(i["index"], x)
        it.invoke()
        b = it.get_tensor(o["index"]).item()
        worst = max(worst, abs(a - b))
        above += a > THRESHOLD
        same += (a > THRESHOLD) == (b > THRESHOLD)
    print(f"3000 inputs: largest difference {worst:.2e}, {above} above {THRESHOLD}, same side {same}/3000")
    assert worst < TOLERANCE and same == 3000, "the tflite doesn't score as the ONNX does"

    # as LVA runs it: audio → openWakeWord's features → the model
    from pyopen_wakeword import OpenWakeWord, OpenWakeWordFeatures
    ww = OpenWakeWord.from_model(tflite)
    feat = OpenWakeWordFeatures.from_builtin()
    audio = (rng.normal(0, 600, 16000 * 6)
             * np.repeat(rng.choice([0.2, 1, 4], 75), 1280)).astype(np.int16)
    embeddings, score = [], None
    for k in range(0, len(audio), 1280):        # 80 ms chunks, as LVA sends them
        for e in feat.process_streaming(audio[k:k + 1280].tobytes()):
            embeddings.append(np.asarray(e).reshape(-1, 96))
            for score in ww.process_streaming(e):
                pass
    x = np.concatenate(embeddings)[-16:].reshape(1, 16, 96).astype(np.float32)
    want = s.run(None, {name: x})[0].item()
    print(f"pyopen-wakeword on 6 s of audio: {score:.6f}, the ONNX on the same features: {want:.6f}")
    assert score is not None and abs(score - want) < TOLERANCE, "pyopen-wakeword scores it differently"


def main(src: str) -> None:
    src = Path(src)
    tflite = src.with_suffix(".tflite")
    convert(src, tflite)
    check(src, tflite)
    # LVA's openWakeWord description, as its own models have it
    src.with_suffix(".json").write_text(json.dumps({
        "type": "openWakeWord",
        "wake_word": "Hey Emkay",
        "model": tflite.name,
        "openWakeWord": {"probability_cutoff": THRESHOLD},
    }, indent=2) + "\n")
    print("wrote", tflite, "and", src.with_suffix(".json"))


if __name__ == "__main__":
    main(sys.argv[1])
