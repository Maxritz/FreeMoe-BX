# Tokenize a text file with gigatoken and write token IDs (uint32) for FreeMoe trainer.
# Usage: python tokenize_gigatoken.py --model Qwen/Qwen2.5-0.5B --input data.txt --output tokens.bin
import argparse, struct, array

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    try:
        import gigatoken as gt
        tok = gt.Tokenizer(args.model)
        with open(args.input, "rb") as f:
            data = f.read()
        ids = tok.encode_bytes(data) if hasattr(tok, "encode_bytes") else tok.encode(data.decode("utf-8", "ignore"))
        arr = array.array("I", ids)
        with open(args.output, "wb") as f:
            arr.tofile(f)
        print("wrote", len(ids), "tokens to", args.output)
    except ImportError:
        print("gigatoken not installed; pip install gigatoken")
        raise

if __name__ == "__main__":
    main()
