from typing import Callable
from tinygrad import Tensor, nn
from tinygrad.helpers import getenv, colored
from tinygrad.nn.datasets import mnist
from tinygrad.nn.state import safe_load, load_state_dict 
from argparse import ArgumentParser
from os import getenv

INF_DEBUG = 0

class Model:
    def __init__(self):
        self.layers: list[Callable[[Tensor], Tensor]] = [
            nn.Conv2d(1, 32, 5), Tensor.relu,
            nn.Conv2d(32, 32, 5), Tensor.relu,
            nn.BatchNorm(32), Tensor.max_pool2d,
            nn.Conv2d(32, 64, 3), Tensor.relu,
            nn.Conv2d(64, 64, 3), Tensor.relu,
            nn.BatchNorm(64), Tensor.max_pool2d,
            lambda x: x.flatten(1), nn.Linear(576, 10)]

    def __call__(self, x:Tensor) -> Tensor: return x.sequential(self.layers)

# returns a list of lists where each sublist has [predicted, expected]
def get_mismatched_predictions(predicted: Tensor, expected: Tensor) -> list[list[int]]:
    # these assertions should never be the case, just leaving them because...
    assert predicted.ndim == 1, "predicted needs to be 1d"
    assert expected.ndim == 1, "expected needs to be 1d"
    assert predicted.shape == expected.shape, f"shape mismatch: predicted = {predicted.shape}, expected = {expected.shape}" 
    # could be rewritten as a list comprehension, but i think
    # that what is going on is more clear when it's written out
    result = []
    for p, e in zip(predicted.tolist(), expected.tolist()):
        if p != e:
            result.append([p, e])
    return result

def run_inference(model, data, labels, batch_size) -> float:
    total = len(data)
    sum_acc = 0
    for i in range(0, total, batch_size):
        data_batch = data[i:i + batch_size]
        label_batch = labels[i:i + batch_size]
        predictions = model(data_batch).argmax(axis=1)
        if INF_DEBUG:
            # will print something like: [[9, 4], [7, 2], [0, 6], [9, 4], [5, 3]]
            # this should be easy to read, for [9, 4]: the model predicted 9 but the
            # expected result was 4.
            print(get_mismatched_predictions(predictions, label_batch))
        sum_acc += ((predictions == label_batch).sum().item())
    mean_acc = sum_acc / total
    return mean_acc

def load_model(filename) -> Model:
    model = Model()
    state = safe_load(filename)
    load_state_dict(model, state)
    return model

def main():
    global INF_DEBUG
    INF_DEBUG = int(getenv("INF_DEBUG", "0"))
    parser = ArgumentParser()
    parser.add_argument("--modelfile", "-m", required=True)
    parser.add_argument("--batch_size", "-s", default=512, type=int)
    args = parser.parse_args()
    filename = args.modelfile
    model = load_model(filename)
    _, _, data, labels = mnist()
    batch_size = args.batch_size
    acc = run_inference(model, data, labels, batch_size)
    rounded_acc = round(acc, 4)
    text_sep = "=" * 30
    print("FINAL RESULTS:")
    print(text_sep)
    print(f"total model accuracy: {rounded_acc * 100}%")
    print(text_sep)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        exit(1)
