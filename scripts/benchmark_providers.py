
import argparse, time, numpy as np
import onnxruntime as ort
from PIL import Image
from statistics import mean

def preprocess(path):
    img = Image.open(path).convert("RGB").resize((224,224))
    arr = np.array(img).astype(np.float32)/255.0
    mean_v = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std_v = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean_v)/std_v
    arr = arr.transpose(2,0,1)[None, ...]
    return arr

def run(sess, x, warmup, runs):
    input_name = sess.get_inputs()[0].name
    for _ in range(warmup):
        _ = sess.run(None, {input_name: x})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = sess.run(None, {input_name: x})
        times.append((time.perf_counter()-t0)*1000)
    return mean(times), min(times)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--image", default="data/sample.jpg")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--runs", type=int, default=50)
    args = p.parse_args()

    x = preprocess(args.image)
    providers = [
        "AMDExecutionProvider",
        "DmlExecutionProvider",
        "CUDAExecutionProvider",
        "CPUExecutionProvider"
    ]

    available = ort.get_available_providers()
    print("Available providers:", available)

    for prov in providers:
        if prov not in available: 
            continue
        print(f"\\n=== {prov} ===")
        sess = ort.InferenceSession(args.model, providers=[prov])
        avg_ms, best_ms = run(sess, x, args.warmup, args.runs)
        print(f"Avg: {avg_ms:.2f} ms | Best: {best_ms:.2f} ms")

if __name__ == "__main__":
    main()
