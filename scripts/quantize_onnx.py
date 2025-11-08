
import argparse, os
from onnxruntime.quantization import quantize_dynamic, QuantType

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    quantize_dynamic(model_input=args.inp, model_output=args.out, weight_type=QuantType.QInt8)
    print("Saved INT8 model:", args.out)

if __name__ == "__main__":
    main()
