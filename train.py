"""Train Lego on Tiny Shakespeare and keep the best weights."""

import argparse
import time

import numpy as np

from lego import checkpoint
from lego.data import get_batch, load_text, split_text
from lego.evaluate import frequency_baseline, score
from lego.loss import cross_entropy
from lego.model import Config, Lego
from lego.optim import Adam, clip_gradients, learning_rate
from lego.tokenizer import WordTokenizer


def report(name, result):
    print(f"{name:<18} val loss {result['loss']:.3f}   "
          f"top-1 {result['top1']:.1%}   top-5 {result['top5']:.1%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--vocab", type=int, default=5000)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="checkpoints/lego.npz")
    args = parser.parse_args()

    train_text, val_text = split_text(load_text())
    tokenizer = WordTokenizer.from_text(train_text, args.vocab)
    train_ids = np.array(tokenizer.encode(train_text))
    val_ids = np.array(tokenizer.encode(val_text))

    rng = np.random.default_rng(args.seed)
    model = Lego(Config(len(tokenizer), dropout=args.dropout), rng)
    context = model.config.context
    parameters = list(model.parameters().values())
    optimizer = Adam(parameters)
    print(f"{sum(p.value.size for p in parameters):,} parameters, "
          f"{len(train_ids):,} training words", flush=True)

    report("word frequencies", score(frequency_baseline(train_ids, len(tokenizer)),
                                     val_ids, context))
    report("untrained", score(model.forward, val_ids, context))

    best = float("inf")
    recent = []
    started = time.perf_counter()
    for step in range(args.steps):
        x, y = get_batch(train_ids, args.batch, context, rng)
        optimizer.zero_grad()
        loss, grad = cross_entropy(model.forward(x, training=True), y)
        model.backward(grad)
        clip_gradients(parameters, max_norm=1.0)
        optimizer.step(learning_rate(step, args.steps, args.lr, warmup=min(100, args.steps // 10)))
        recent.append(loss)

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            result = score(model.forward, val_ids, context)
            print(f"[{time.perf_counter() - started:5.0f}s] train loss {np.mean(recent):.3f}")
            recent.clear()
            report(f"step {step + 1}", result)
            if result["loss"] < best:
                best = result["loss"]
                checkpoint.save(args.out, model, tokenizer)
                print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
