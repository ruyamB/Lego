"""Score next-word predictions on held-out text."""

import numpy as np

from lego.loss import cross_entropy


def score(predict, ids, context, batch_size=64):
    """Return loss, top-1 and top-5 accuracy of predict(inputs) -> logits.

    Accuracy skips positions whose true word is <unk> (id 0) and never lets
    <unk> count as a guess: naming "some rare word" is not a real prediction.
    """
    ids = np.asarray(ids)
    count = (len(ids) - 1) // context
    inputs = ids[: count * context].reshape(count, context)
    targets = ids[1 : count * context + 1].reshape(count, context)

    loss = top1 = top5 = known = 0
    for start in range(0, count, batch_size):
        x, y = inputs[start : start + batch_size], targets[start : start + batch_size]
        logits = predict(x)
        loss += cross_entropy(logits, y)[0] * y.size
        keep = y != 0
        guesses = logits[keep][:, 1:]
        answers = y[keep] - 1
        best = np.argpartition(guesses, -5, axis=-1)[:, -5:]
        top5 += int((best == answers[:, None]).sum())
        top1 += int((guesses.argmax(axis=-1) == answers).sum())
        known += len(answers)
    return {"loss": loss / targets.size, "top1": top1 / known, "top5": top5 / known}


def frequency_baseline(train_ids, vocab_size):
    """A predictor that ignores context and only knows how common each word is."""
    counts = np.bincount(train_ids, minlength=vocab_size) + 1  # +1: nothing is impossible
    logits = np.log(counts / counts.sum())
    return lambda x: np.broadcast_to(logits, (*x.shape, vocab_size))
