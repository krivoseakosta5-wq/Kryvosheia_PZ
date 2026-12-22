# Session 2.3. Practical: Feedforward and Convolutional Networks, Object Detection

*🇺🇦 [Переглянути українською](./README_ua.md)*

## Practical tasks

Work individually or in pairs. Each part below has a starter notebook in
`assets/` with function stubs and docstrings — implement the functions
yourself, then run the notebook's self-check cells to confirm your numbers
against this README's tables. Use "Detailed lesson material" below as the
reference for *what* each function should do, not something to copy-paste
wholesale.

**Part 1 — Forecasting (tasks 1-4).** Work in
[`assets/fnn_forecasting_starter.ipynb`](assets/fnn_forecasting_starter.ipynb).

1. **Load, split, and scale.** Load the California housing dataset exactly
   as in lesson 1.3 (`fetch_california_housing(as_frame=True)`, 80/20
   split, `random_state=42`), then standardize the features with
   `StandardScaler` fit on the training set only. *Done when:* your
   `X_train`/`X_test` shapes match lesson 1.3's `(16512, 8)`/`(4128, 8)`,
   and you've printed the scaled training features' mean and standard
   deviation per column to confirm they're close to 0 and 1.
2. **Build and train the network.** Define the feedforward network from
   this lesson's code (8 → 128 → 64 → 1, ReLU activations), train it for
   150 epochs with the exact loss, optimizer, and batch size given below,
   and print the train/test MSE every 10 epochs. *Done when:* you can show
   your own loss table and state, using your numbers, at which epoch the
   test MSE was lowest.
3. **Baseline check against lesson 1.3.** Add your trained network's final
   test MSE and MAE as a fourth row to lesson 1.3's comparison table
   (baseline / linear regression / gradient boosting). *Done when:* you can
   state, using the actual numbers, whether the neural network beat
   gradient boosting — and if not, by how much it lost.
4. **Diagnose overfitting from the training curve itself.** Using your
   task 2 loss table, compare the epoch with the lowest test MSE to the
   final (150th) epoch. *Done when:* you can state both epochs' train and
   test MSE, name whether training all the way to epoch 150 helped or hurt
   generalization compared to stopping earlier, and connect this to lesson
   1.1's overfitting diagram.
**Part 2 — Image classification (tasks 5-8).** Work in
[`assets/cnn_classification_starter.ipynb`](assets/cnn_classification_starter.ipynb).

5. **Two baselines, not one.** Before training any convolutional network,
   establish two reference points on the Fashion-MNIST test set: (a) a
   trivial majority-class baseline, and (b) a plain feedforward network —
   flatten every image into a 784-length vector and train it with no
   convolution at all, for 5 epochs, using the code below. *Done when:* you
   can state both baseline numbers and, for (b), how many parameters that
   network has.
6. **Build and train the CNN.** Define the convolutional network from this
   lesson's code and train it for the same 5 epochs on the same data.
   *Done when:* you have a per-epoch test-accuracy table and can state the
   final test accuracy and the network's total parameter count.
7. **Did the convolution earn its complexity?** Compare the CNN's final
   accuracy and parameter count directly against task 5's feedforward
   baseline. *Done when:* you can state, using both numbers together,
   whether the CNN beat the plain network — and whether it needed *more*
   parameters to do it.
8. **Diagnose the mistakes, not just the score.** For the trained CNN,
   compute a confusion matrix (`sklearn.metrics.confusion_matrix`) over
   the 10 classes and print the 5 most common misclassified (true,
   predicted) pairs. *Done when:* you can name two specific classes the
   network confuses most often and give a plausible visual reason why.

> **Setup, before task 9:** run `pip install -r ../requirements.txt` again
> (from this lesson's folder, in the same `(.venv)` as lesson 1.3 — no new environment) — the file's later entries add `rfdetr[train]`
> on top of the FNN/CNN packages tasks 1-8 already needed. Expect a large,
> slow first install (it pulls in `transformers`, `pytorch-lightning`, and
> `opencv`). Fine-tuning in task 11 runs on CPU; budget 30-75 minutes for
> the full run depending on your machine and what else is running on it —
> start it early and work through tasks 9-10 while it trains.
>
> **On an Intel Mac:** stop here — `rfdetr` always pulls in a `transformers`
> release that requires PyTorch 2.4+, and PyPI has no such PyTorch build for
> Intel Macs (it stops at 2.2.2), so no version pin fixes this locally. Do
> tasks 9-12 on [Google Colab](https://colab.research.google.com/) instead,
> which ships a current PyTorch preinstalled.

**Part 3 — Object detection (tasks 9-12).** Work in
[`assets/detection_finetune_starter.ipynb`](assets/detection_finetune_starter.ipynb).

9. **Apply a pretrained detector to a real photo.** Load `RFDETRNano` (no
   training) and run it on any photo with everyday objects — a phone photo,
   or the demo image used below. *Done when:* you can list every detected
   class and its confidence score, and confirm by eye that the boxes are in
   roughly the right place.
10. **Establish the zero-shot baseline on your own classes — before training
    anything.** Generate this lesson's dataset (`assets/generate_gearbolt_dataset.py`),
    then run the *same* pretrained model from task 9 on one of its validation
    images. *Done when:* you can state how many of the custom objects it
    detected (it should be at or near zero — "gear" and "bolt" are not among
    COCO's 80 classes) and explain in one sentence why that's expected, not a
    bug. This is the mandatory baseline the course requires before any
    training claim is meaningful.
11. **Fine-tune and track the curve.** Run the fine-tuning code below for at
    least 10-12 epochs, printing validation mAP after every epoch. *Done
    when:* you have your own epoch-by-epoch mAP@50:95 table and can state the
    epoch after which it stopped improving in any meaningful way.
12. **Compare against the baseline, then question the number.** Run the
    fine-tuned model on the *same* validation image from task 10 and describe
    the concrete before/after difference (detections went from N to M, at
    what confidence). Then: this dataset's validation mAP will likely reach
    very close to 1.0. *Done when:* you can explain, using this lesson's
    "Detection quality metrics" and "Is 100% mAP overfitting?" sections below,
    why a perfect validation score here does **not** mean the model would
    detect real gears and bolts in a photograph.

## Detailed lesson material

> **Setup:** `pip install -r ../requirements.txt` (from this lesson's
> folder) before running any of the code below. Use the same `(.venv)` as
> lesson 1.3 — no new environment — and confirm with `python modules/01-classical-ml/check_env.py 2`
> from the repository root.

### 9,473 learned weights against a fistful of trees

> Lesson 1.3 already crowned a winner on this exact dataset:
`HistGradientBoostingRegressor`, at a test MSE of 0.22 — five times better
than plain linear regression's 0.56. Today you build a feedforward network
from lessons 2.1-2.2's exact building blocks — real neurons, real
activation functions, a real training loop — and point it at the same
data, the same split, the same evaluation. It has 9,473 learned weights
against gradient boosting's few hundred shallow trees; it would be
reasonable to expect the fancier tool to win by an even wider margin. By
the end of this task you'll have the actual number, not a guess — and
it's a genuinely useful thing to know before reaching for a neural network
on a plain tabular dataset again.

### Loading, splitting, and — new this lesson — scaling

```python
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

data = fetch_california_housing(as_frame=True)
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

Lesson 1.3 fed `LinearRegression` and `HistGradientBoostingRegressor` the
*unscaled* features, and that was fine — neither algorithm's math cares
about a feature's raw scale. A neural network trained by gradient descent
does care, and lesson 2.2 already showed you exactly why: recall the loss
landscape's bowl shape, and how a learning rate that's fine for one
dimension can overshoot badly in another. A feature like `Population`
(ranging into the thousands) next to `AveBedrms` (ranging around 1) turns
that bowl into a narrow canyon — steep in one direction, nearly flat in
another — and a single learning rate that works for one axis will crawl or
oscillate on the other. `StandardScaler` (already familiar from lesson
1.3's clustering practical, there for a different reason — distance
calculations, not gradient descent) puts every feature on a comparable
scale, turning that canyon back into a well-behaved bowl.

### Defining the network

```python
import torch
import torch.nn as nn

class FNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.net(x)

model = FNN()
print(sum(p.numel() for p in model.parameters()))  # 9473
```

Every piece here is vocabulary from lesson 2.2: `nn.Linear(8, 128)` is
128 neurons, each computing lesson 2.1's `w·x + b` over the 8 input
features; `nn.ReLU()` is the activation function from lesson 2.1's table;
the final `nn.Linear(64, 1)` has *no* activation — an output layer for
regression is linear, exactly per that same table. Three linear layers,
`8×128 + 128`, `128×64 + 64`, and `64×1 + 1`, sum to exactly **9,473**
trainable weights — every one of them found by the gradient descent update
rule lesson 2.2 derived by hand, now running automatically.

### Loss, optimizer, and the training loop

```python
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_t = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)
X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_t = torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1)

train_ds = torch.utils.data.TensorDataset(X_train_t, y_train_t)
train_loader = torch.utils.data.DataLoader(train_ds, batch_size=64, shuffle=True)

for epoch in range(150):
    model.train()
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
```

`nn.MSELoss()` is lesson 2.2's regression loss, exactly as named in that
lesson's loss-function table. `torch.optim.Adam` is the adaptive optimizer
lesson 2.2 mentioned as an alternative to plain gradient descent — it
still subtracts a gradient-based update from every weight, it just adapts
the effective step size per weight automatically instead of using one
fixed learning rate everywhere. `DataLoader(..., batch_size=64)` is lesson
2.2's mini-batch gradient descent, made concrete: each `for xb, yb in
train_loader` step updates the weights using only 64 rows at a time, not
all 16,512 — one full pass through the loader is one **epoch**, matching
lesson 2.2's vocabulary exactly.

```mermaid
flowchart LR
    RAW["California housing<br/>16,512 train / 4,128 test"] --> SCALE["StandardScaler<br/>(fit on train only)"]
    SCALE --> DEF["Define FNN<br/>8 -> 128 -> 64 -> 1, ReLU"]
    DEF --> LOOP["Train loop: 150 epochs<br/>Adam, MSELoss, batch_size=64"]
    LOOP --> EVAL["Evaluate: train MSE & test MSE<br/>every epoch"]
    EVAL --> COMPARE["Compare to lesson 1.3's<br/>baseline / linear / boosting"]
```

### Watching the network learn — and watching it start to overfit

Results from this exact code (PyTorch 2.13, scikit-learn 1.9; your numbers
may shift slightly with a different library version or random seed, but
the pattern below won't):

| Epoch | Train MSE | Test MSE | Gap (test − train) |
|---|---|---|---|
| 1 | 0.389 | 0.395 | 0.006 |
| 30 | 0.244 | 0.278 | 0.034 |
| 60 | 0.225 | 0.279 | 0.054 |
| 90 | 0.205 | 0.281 | 0.076 |
| 120 | 0.213 | 0.292 | 0.079 |
| 150 | 0.215 | 0.300 | 0.085 |

This is lesson 1.1's overfitting diagram, reproduced in a training curve
instead of a fitted line: train MSE keeps drifting downward while test MSE
stops improving and the gap between them steadily widens — the network is
increasingly fitting details of the training set that don't generalize.
Look closer at the full per-epoch record, though, and the best individual
result the whole run produced wasn't at epoch 150 at all: test MSE bottoms
out at **0.270 at epoch 137**, then gets *worse* over the final 13 epochs
even as train MSE keeps falling. Training longer was not "more thorough" —
past that point, it was actively hurting the number that actually matters.

### Did the neural network earn its complexity?

Extending lesson 1.3's comparison table with today's result:

| Model | Test MSE | Test MAE |
|---|---|---|
| Baseline (`DummyRegressor`, mean) | 1.31 | 0.91 |
| Linear regression | 0.56 | 0.53 |
| Gradient boosting | 0.22 | 0.31 |
| Feedforward neural network (150 epochs) | 0.30 | 0.37 |

The honest result: this feedforward network convincingly beats linear
regression (a real, non-trivial jump, exactly the kind lesson 1.3's "did
it earn its complexity" framing asks you to check for), but it does
**not** beat gradient boosting — and even using the best-epoch checkpoint
(test MSE 0.270 at epoch 137) it still doesn't close that gap. This isn't
a sign anything went wrong. It's a widely-documented, real property of
tabular data specifically: gradient-boosted trees are frequently the
strongest off-the-shelf choice on structured, spreadsheet-shaped data,
while neural networks' real advantage shows up on the unstructured
data — images, audio, text — that this lesson's next two parts (image
classification, then object detection) turn to, and that Module 3
continues with. Reaching for a neural network here would have been added
complexity that didn't earn its keep; recognizing that, with real numbers
instead of an assumption, is the actual skill this task is teaching.

### Fighting overfitting: a preview

Today's loss table showed the *symptom* — a widening train/test gap and a
best result that arrived before the final epoch. Three standard techniques
treat the *cause*, each in a different way: **early stopping** (simply
stop training, and keep the checkpoint, once test/validation performance
stops improving — the most direct response to what epoch 137 vs. 150
just showed you), **dropout** (randomly zero out a fraction of neurons
during training, forcing the network to not over-rely on any single one),
and **weight decay/L2 regularization** (penalize large weights directly in
the loss, discouraging the network from fitting noise with extreme
weight values). None of these change the architecture or the data — each
is a small, deliberate change to *how* training proceeds, and implementing
them yourself is the first topic of this lesson's independent study.

### From tabular forecasting to image classification

The feedforward network above worked on eight numeric, tabular features.
The next stretch of this lesson keeps the identical training loop —
forward pass, loss, backward pass, update — but changes what the input
looks like: real, unstructured image data, and the convolutional layers
lesson 2.2 introduced to process it.

### A smaller network that wins

> Lesson 2.2 promised that weight sharing lets a convolutional layer do
more with less. This part of the practical puts an exact number on that
promise, on a real classification task: a convolutional network with
**105,866** parameters against a plain feedforward network with **109,386**
— the CNN has *fewer* learned weights and still ends up *more* accurate.
This isn't a cherry-picked example; it's what training both networks on
the same data, for the same 5 epochs, actually produces, and by the end of
this stretch you'll have run it yourself.

### Framing the task

Image classification is supervised learning (lesson 1.1) with a specific
shape: the input is an image, represented as a tensor of
`(channels, height, width)` — PyTorch's convention is channels first, so a
28×28 grayscale image is a `(1, 28, 28)` tensor, not `(28, 28, 1)` — and
the output is one of `K` fixed class labels. That makes it multi-class
classification exactly as lesson 2.1's table specified: a softmax output
layer, trained against cross-entropy loss. Today's dataset,
**Fashion-MNIST**, is 70,000 grayscale 28×28 images of clothing across 10
categories (T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt,
Sneaker, Bag, Ankle boot) — a deliberately harder, drop-in modern
replacement for the original handwritten-digit MNIST, still small enough
to train in a single practical session.

```python
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader

transform = transforms.ToTensor()  # also rescales pixels from [0, 255] to [0, 1]
train_ds = torchvision.datasets.FashionMNIST(".", train=True, download=True, transform=transform)
test_ds = torchvision.datasets.FashionMNIST(".", train=False, download=True, transform=transform)

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)
```

`transforms.ToTensor()` does two jobs at once: it converts the image into
a PyTorch tensor, and it rescales every pixel from the raw `0-255` integer
range to `0.0-1.0`. That's the image equivalent of the `StandardScaler`
used earlier in this lesson — putting inputs on a well-behaved scale
before gradient descent sees them — except every pixel already shares the
same natural units (light intensity), so a simple fixed rescale is
enough; there's no per-feature mismatch to correct for the way there was
across `Population` and `AveBedrms` in this lesson's earlier tabular data.

### The baseline: a plain feedforward network, flattened

```python
import torch.nn as nn

class FNNBaseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28*28, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 10)
        )
    def forward(self, x):
        return self.net(x)
```

`nn.Flatten()` collapses the `(1, 28, 28)` image into a single 784-length
vector, discarding every notion of "which pixels are next to which" —
exactly the lesson 2.1/2.2 criticism of feeding images to a dense network.
This network has **109,386** parameters (`784·128+128 + 128·64+64 +
64·10+10`). Trained for 5 epochs, it reaches **87.03%** test accuracy —
already far ahead of the majority-class baseline's exact **10.00%** (the
test set is perfectly balanced, 1,000 images per class), which is itself
worth noting: a plain feedforward network is not hopeless on this task,
it's just leaving accuracy on the table by ignoring spatial structure
entirely.

### The convolutional network

```python
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32*7*7, 64), nn.ReLU(),
            nn.Linear(64, 10)
        )
    def forward(self, x):
        return self.fc(self.conv(x))
```

This is lesson 2.2's exact vocabulary, assembled into a working classifier.
Tracing the shape with lesson 2.2's output-size formula — a direct rerun
of its practical task 8 on real data:

| Layer | Operation | Output shape |
|---|---|---|
| Input | — | 1×28×28 |
| `Conv2d(1,16,3,pad=1)` + ReLU | conv | 16×28×28 |
| `MaxPool2d(2)` | pool | 16×14×14 |
| `Conv2d(16,32,3,pad=1)` + ReLU | conv | 32×14×14 |
| `MaxPool2d(2)` | pool | 32×7×7 |
| `Flatten` | reshape | 1,568 |
| `Linear(1568,64)` + ReLU, `Linear(64,10)` | classifier head | 10 |

That last row is lesson 2.2's "flatten, then hand off to an ordinary
feedforward classifier" pattern, made literal: everything before `Flatten`
is the convolutional feature extractor; everything after it is exactly
the trained-by-gradient-descent feedforward network from earlier in this
lesson, just with a richer 1,568-number input than raw pixels would give
it.

### Loss, training, and a genuine PyTorch gotcha

```python
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(5):
    model.train()
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
```

One detail worth knowing before it causes a confusing bug: lesson 2.1's
table says a multi-class classifier's output layer is softmax. The network
above has **no softmax layer** — its last line is `nn.Linear(64, 10)`,
producing raw, unbounded scores called **logits**. That's deliberate:
PyTorch's `nn.CrossEntropyLoss` applies softmax *internally* and expects
raw logits as input. Applying softmax yourself before passing predictions
to `CrossEntropyLoss` doesn't raise an error — it silently computes
softmax of an already-softmaxed vector, which trains a subtly wrong model.
The rule to remember: build the network's output layer as plain linear,
and let the loss function own the softmax.

```mermaid
flowchart LR
    IMG["FashionMNIST image<br/>1x28x28, ToTensor"] --> CONV["Conv+ReLU+Pool<br/>(twice, growing depth)"]
    CONV --> FLAT["Flatten to 1568"]
    FLAT --> FC["Linear -> ReLU -> Linear(10)<br/>raw logits, no softmax"]
    FC --> LOSS["CrossEntropyLoss<br/>(softmax applied internally)"]
    LOSS --> UPDATE["Adam update<br/>(lesson 2.2's training loop)"]
```

### Results: did the convolution earn its complexity?

Both networks trained identically — same data, same 5 epochs, same Adam
optimizer, same batch size:

| Model | Parameters | Test accuracy (epoch 5) |
|---|---|---|
| Majority-class baseline | 0 | 10.00% |
| Feedforward network (flattened) | 109,386 | 87.03% |
| Convolutional network | 105,866 | 88.48% |

The CNN's accuracy gain over the flattened network — about 1.45 percentage
points, roughly an 11% relative cut in the error rate — is real but
modest, and that's an honest result worth sitting with rather than
smoothing over: Fashion-MNIST's images are small, centered, and
low-resolution, exactly the conditions under which a plain feedforward
network can partially compensate for ignoring spatial structure just by
being given enough parameters and enough data. What makes the comparison
convincing isn't the gap in accuracy alone — it's that the CNN reached it
with *fewer* parameters, which is weight sharing (lesson 2.2) doing
exactly what it was described as doing, verified on data instead of taken
on faith.

### Diagnosing errors: which classes actually get confused

An aggregate accuracy number hides *where* a classifier struggles, exactly
as lesson 1.3's aggregate MSE hid its worst rows. A confusion matrix over
10 classes is a lot to read at once, so start from its most common
mistakes instead:

```python
from sklearn.metrics import confusion_matrix
# after collecting all_preds, all_labels as flat arrays:
cm = confusion_matrix(all_labels, all_preds)
```

On this exact run, the CNN's most common confusions (true → predicted,
out of 10,000 test images):

| True class | Predicted as | Count |
|---|---|---|
| Shirt | T-shirt/top | 163 |
| Shirt | Pullover | 137 |
| Shirt | Coat | 114 |
| Coat | Pullover | 101 |
| Pullover | Coat | 72 |

Every single one of the top confusions is between upper-body garments —
Shirt, T-shirt/top, Pullover, and Coat all involve a similar silhouette at
28×28 resolution, while classes like Trouser, Bag, and Sandal are barely
confused with anything. This isn't a training bug to fix; it's the model
finding genuinely ambiguous cases, the same way lesson 1.3's model
struggled specifically on the California housing dataset's price-cap
artifact. Printing the specific confused pairs turned "88.48% accurate"
into an actual, checkable claim about *which* 11.52% of images are hard —
exactly the diagnostic habit lesson 1.3 built toward.

### From classifying one object to finding many

The CNN above answered a single question per image — which of 10 classes
is this? The final stretch of this lesson asks a harder question: for a
photo containing an unknown number of objects, what are they, and where?

### Zero detections, then a perfect score

> Point a general-purpose, COCO-pretrained object detector at a photo of two
cats and a couple of remote controls, and it correctly finds all four, with
confidence scores above 0.88, in under half a second on a CPU. Point that
exact same model at a photo of a gear and a bolt — two everyday mechanical
parts, arguably *easier* shapes than a cat — and it finds **nothing at all**.
Not "low confidence," not "wrong class": zero detections. The model was never
taught those two objects exist. Twenty-five epochs of fine-tuning later, on
120 images generated by a 130-line Python script, the same architecture
correctly localizes and labels both objects with confidence above 0.94. This
final part of the lesson walks through both halves of that gap: applying a
pretrained detector to what it already knows, and teaching it something it
doesn't.

### From classification to detection: one more question to answer

The CNN classifier earlier in this lesson answered one question per image:
*what class is this?* **Object detection** answers two questions, for a
variable number of objects in the same image: *what is it, and where?*
"Where" is expressed as a **bounding box** — most commonly `[x, y, width,
height]` (the convention this lesson's dataset uses) or `[x_min, y_min,
x_max, y_max]` — and a real photo can contain zero, one, or many objects,
each needing its own box and label. That's a fundamentally different
output shape than that classifier's fixed 10-number class-probability
vector, and it's *why* object detection needed its own family of
architectures rather than just a classifier with extra outputs bolted on.

```mermaid
flowchart LR
    IMG["Input image"] --> DET["Detector"]
    DET --> BOXES["N bounding boxes,<br/>each with a class + confidence"]
    BOXES --> EX1["box: cat, 0.96,<br/>x=14 y=54 w=302 h=419"]
    BOXES --> EX2["box: remote, 0.91,<br/>x=40 y=74 w=136 h=44"]
```

### From YOLO to DETR: the field's move away from hand-tuned post-processing

For most of the last decade, real-time detection meant some flavor of
**YOLO** ("You Only Look Once"): a CNN predicts many candidate boxes at once
from a grid of pre-defined **anchor boxes**, then a separate, hand-written
post-processing step called **non-maximum suppression (NMS)** throws away
duplicate, overlapping boxes for the same object, keeping only the
highest-confidence one. NMS works, but it's a fixed algorithm with its own
threshold to tune, and it can be wrong (dropping a genuinely separate object
that happens to overlap another).

RF-DETR (**R**oboflow's real-time **D**etection **TR**ansformer — the model
this lesson uses) belongs to a newer lineage that removes NMS entirely. Its
backbone is a pretrained vision transformer (DINOv2), and its detection head
follows the DETR family's approach (Carion et al., 2020, linked below):
during training, a **bipartite matching** step (the Hungarian algorithm)
assigns exactly one predicted box to each ground-truth box, so the model is
trained to directly predict one clean set of boxes rather than many redundant
candidates. Lesson 2.1 introduced the transformer's **attention** mechanism
for sequences of text; here the same mechanism lets a fixed set of "object
query" vectors attend over the whole image at once and each settle on at
most one object. The newest YOLO generation (YOLO26, named in this lesson's
official scope alongside RF-DETR) has converged on the same idea from the
other direction, dropping NMS via consistent one-to-one training assignments
— the classic YOLO-vs-DETR distinction is blurring, and "no NMS" is quickly
becoming the field's default rather than DETR's exclusive trick.

```mermaid
flowchart TD
    A["Classic YOLO (anchor-based)"] --> A1["many candidate boxes<br/>from a fixed anchor grid"]
    A1 --> A2["hand-written NMS<br/>discards duplicates"]
    A2 --> A3["final boxes"]
    B["RF-DETR / YOLO26 (NMS-free)"] --> B1["fixed set of object queries,<br/>attention over the whole image"]
    B1 --> B2["one-to-one matching<br/>learned during training"]
    B2 --> B3["final boxes, no post-processing"]
```

### Transfer learning: the new idea this lesson adds

Every practical task so far in this lesson trained a network **from
scratch**: earlier in this lesson, the forecasting FNN and the
Fashion-MNIST CNN both started from randomly initialized weights and
learned everything from their own training data. This final part
introduces **transfer learning**: start from a model already trained
on a large, general dataset (RF-DETR Nano ships pretrained on the 80-category
Microsoft COCO dataset — the cats-and-remotes photo below is COCO's own
canonical example image), and **fine-tune** it on a small, specific dataset
instead of training from zero. The pretrained backbone already knows how to
extract generically useful visual features — edges, textures, shapes,
object-like regions — from lesson 2.2's convolutional vocabulary (RF-DETR's
own backbone uses a vision transformer rather than convolutions, but the
underlying idea of "detectable features long before you know what a `gear`
is" is identical). Fine-tuning only has to teach the model *which* of those
already-useful features indicate "gear" versus "bolt," not how to see at
all — which is exactly why a 120-image dataset works here when the
from-scratch CNN earlier in this lesson needed 60,000 Fashion-MNIST images.

### Application: a pretrained detector on a stock photo

```python
from rfdetr import RFDETRNano
from rfdetr.assets.coco_classes import COCO_CLASSES
from PIL import Image

model = RFDETRNano(device="cpu")  # see the CPU/MPS note below before changing device
img = Image.open("cats.jpg")       # the classic COCO demo image: two cats, two remotes
detections = model.predict(img, threshold=0.5)

for box, cls_id, conf in zip(detections.xyxy, detections.class_id, detections.confidence):
    print(COCO_CLASSES[cls_id], round(float(conf), 3), box)
```

Run on the well-known `000000039769.jpg` COCO validation image (two cats on
a couch, two remote controls) this produces, with no training involved:

| Class | Confidence | Box (x0, y0, x1, y1) |
|---|---|---|
| cat | 0.962 | (14, 54, 317, 474) |
| remote | 0.913 | (40, 74, 176, 118) |
| remote | 0.910 | (334, 77, 371, 188) |
| cat | 0.888 | (348, 26, 639, 375) |

![The pretrained RF-DETR Nano model correctly draws boxes around both cats and both remote controls in the COCO demo photo, each labeled with its class and confidence score](assets/pretrained-detection-demo.jpg)

Total inference time for this single image on a CPU: under half a second.
`cat` and `remote` are both among COCO's 80 categories, so this is exactly
what "application" means: pointing an already-capable model at a new photo,
zero training required. `bear` is also a COCO category, incidentally — most
wild animal species are not, which is exactly the same gap this lesson's
`gear`/`bolt` example demonstrates, just with mechanical parts instead of
wildlife.

### Preparing and labeling a custom dataset

The moment your objects of interest aren't among COCO's 80 categories — as with
this lesson's `gear` and `bolt`, deliberately chosen because they aren't —
"application" stops being enough and you need "fine-tuning" on your own
labeled data. RF-DETR (like most modern detectors) expects the **COCO
annotation format**: a `train/`, `valid/`, and `test/` folder, each holding
its images plus one `_annotations.coco.json` with three lists:

```json
{
  "images": [{"id": 1, "file_name": "train_0000.jpg", "width": 320, "height": 320}],
  "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [180.7, 130.7, 80.5, 80.5], "area": 6483.5, "iscrowd": 0}],
  "categories": [{"id": 1, "name": "gear"}, {"id": 2, "name": "bolt"}]
}
```

`bbox` is `[x, y, width, height]` in pixels, matching the format lesson 2.2's
convolution arithmetic already made you comfortable measuring in. In a real
project, producing this JSON means manually drawing boxes with a tool like
[Roboflow Annotate](https://roboflow.com/annotate), [CVAT](https://www.cvat.ai/),
or [LabelImg](https://github.com/HumanSignal/labelImg) (all linked below) —
the single most time-consuming step in any real detection project. This
lesson sidesteps that manual labeling step for a reproducible classroom
exercise: [`assets/generate_gearbolt_dataset.py`](assets/generate_gearbolt_dataset.py)
*programmatically draws* 170 images of two classes — a toothed gear and a
hex-headed bolt, neither in COCO — over cluttered backgrounds, and writes
out the exact COCO JSON above with zero manual clicking, while still
producing a real dataset with real (if easy) label ambiguity to detect:

```
python assets/generate_gearbolt_dataset.py
```

produces (seeded, so this is exactly what you'll get too):

| Split | Images | Annotations |
|---|---|---|
| train | 120 | 241 |
| valid | 30 | 57 |
| test | 20 | 39 |

![One generated training image with its COCO-format bounding boxes drawn on top: a magenta gear, an olive gear, and a magenta bolt, each in its own red box](assets/gearbolt-dataset-sample.jpg)

### The zero-shot baseline: what fine-tuning actually has to beat

Per this lesson's guardrail (task 10), before training anything: point the
unmodified pretrained model from the "Application" section at this new
dataset.

```python
model = RFDETRNano(device="cpu")
img = Image.open("gearbolt/valid/valid_0000.jpg")
detections = model.predict(img, threshold=0.3)
print(len(detections))  # 0
```

![The pretrained model, with no fine-tuning, draws no boxes at all on a validation image containing one gear and one bolt](assets/gearbolt-before-finetune.jpg)

Zero. This is the number every fine-tuning claim in this lesson has to beat,
recorded *before* writing a single line of training code — exactly the
baseline-first habit every practical since lesson 1.3 has built.

### Detection quality metrics: IoU, AP, and mAP

Classification's accuracy/precision/recall (lesson 1.2) don't directly apply
here, because a detector's mistake isn't just "wrong class" — a box can also
be in slightly the wrong place. **Intersection over Union (IoU)** measures
box quality: the overlap area between a predicted box and the true box,
divided by their combined (union) area.

```
IoU = area(predicted ∩ ground truth) / area(predicted ∪ ground truth)
```

IoU is 1.0 for a perfect box, 0.0 for boxes that don't touch at all. A
prediction only counts as a **true positive** if its class is correct *and*
its IoU against the matching ground-truth box clears some threshold — COCO's
convention, which this lesson's tables follow, checks this at every
threshold from 0.50 to 0.95 in steps of 0.05. From there:

- **AP (Average Precision)** for one class is the area under that class's
  precision-recall curve, swept across every possible confidence threshold
  at once — it summarizes "how good is the ranking of this class's
  predictions" as a single number, without committing to one fixed
  confidence cutoff.
- **mAP (mean AP)** is AP averaged across all classes. **mAP@50** uses only
  the IoU=0.50 threshold (a looser, "roughly in the right place" bar);
  **mAP@50:95** (sometimes written `mAP_50_95`) averages AP across all ten
  IoU thresholds from 0.50 to 0.95 — a much stricter, tighter-localization
  bar, and the headline number this lesson's tables report.
- **Precision/Recall/F1** *can* still be computed the classification way,
  but only after picking one fixed confidence threshold — which is exactly
  why mAP (threshold-free) is the field's standard metric instead.

That last distinction isn't academic — this lesson's own training run hit it
directly. After just one epoch of fine-tuning, "gear" scored **AP 0.827**
(a strong ranking-quality score) but **F1 0.000** (at the fixed threshold
used for that summary) — the model was already ranking gear-image regions
correctly relative to everything else, but its raw confidence scores hadn't
yet climbed past the fixed cutoff used for the threshold-based row. Two
epochs later, both numbers agreed. A model can be quietly right before it's
confidently right, and mAP is the metric built to notice the first kind of
"right."

### A genuine gotcha: automatic mixed precision on a "CPU that isn't quite a CPU"

RF-DETR enables automatic mixed precision (AMP) by default for speed. On
this lesson's machine — an Intel Mac — `torch.backends.mps.is_available()`
reports `True` (Apple's GPU-acceleration backend appears available), even
though `device="cpu"` was explicitly requested and MPS doesn't actually work
on this hardware. RF-DETR's precision-selection logic checks MPS
availability rather than which device is actually training, picks
`fp16`-based autocast because of that, and PyTorch Lightning then silently
promotes it to `bf16-mixed` (since plain fp16 autocast isn't supported on
CPU) — a mode the library's own source comments describe as roughly **13x
slower than plain fp32 on CPU**, for zero benefit. This cost real
troubleshooting time while preparing this lesson: two epochs took several
minutes each until this was found. The fix is one keyword:

```python
model = RFDETRNano(device="cpu", amp=False)  # skip AMP entirely on CPU
```

If you're training on an actual CUDA GPU, leave `amp` at its default — this
gotcha is specific to CPU training on a machine where MPS is (incorrectly,
in this case) reported as available.

### Fine-tuning

```python
from rfdetr import RFDETRNano

model = RFDETRNano(
    device="cpu",
    resolution=224,        # lower than the 384 default, for CPU speed
    freeze_encoder=True,   # train only the detection head, not the backbone
    amp=False,             # see the gotcha above
)

model.train(
    dataset_dir="gearbolt",
    epochs=25,
    batch_size=4,
    grad_accum_steps=1,   # RF-DETR's default (4) changes the effective batch
                           # size and epoch count needed to converge — keep
                           # this explicit if you want the curve below to match
    output_dir="rundir",
)
```

`freeze_encoder=True` is this lesson's second deliberate CPU-budget
trade-off, alongside the reduced resolution: it trains only RF-DETR's
detection head (the query embeddings and the classification/box-regression
layers), leaving the pretrained DINOv2 backbone's weights untouched. This
means backpropagation never has to compute gradients through the backbone's
many transformer layers — a real speedup on CPU — at the cost of not
adapting the backbone's own features to this specific dataset. For a small,
visually simple dataset like this one, the pretrained backbone's generic
features are already good enough; on a GPU, or with a harder, more visually
diverse dataset (real photographs, not clean synthetic renders), unfreezing
the backbone (`freeze_encoder=False`, RF-DETR's default) usually pays for
its extra compute with meaningfully higher accuracy.

### Watching it learn: the real training curve

Validation mAP@50:95, from this exact run (RF-DETR 1.9, PyTorch 2.13; your
numbers may shift slightly with a different version or run, but the shape of
the curve won't):

| Epoch | mAP@50:95 | mAP@50 |
|---|---|---|
| 1 | 0.903 | 0.920 |
| 2 | 0.966 | 0.999 |
| 3 | 0.978 | 0.996 |
| 5 | 0.987 | 0.998 |
| 10 | 0.989 | 0.999 |
| 15 | 0.988 | 1.000 |
| 20 | 0.996 | 1.000 |
| 25 | 0.996 | 1.000 |

mAP@50 — the looser "roughly the right place" metric — is already effectively
perfect by epoch 2. The stricter mAP@50:95 keeps inching up and jittering in
a narrow band (0.978-0.996) for the rest of the run: real noise from a
30-image validation set, not a meaningful trend. **In practice, this dataset
has nothing left to teach the model past epoch 10 or so** — task 11's "state
the epoch after which it stopped improving" should land somewhere in that
range, not at epoch 25. The full 25-epoch run above exists to show you that
plateau directly, in real numbers, rather than asking you to take "it
converges early" on faith.

### Final result, against the baseline

```python
metrics = model.evaluate(split="test", dataset_dir="gearbolt")
print(metrics)
```

| | Baseline (zero-shot, no training) | Fine-tuned (25 epochs) |
|---|---|---|
| Detections on a validation image (1 gear, 1 bolt) | 0 | 2 — gear 0.96, bolt 0.94 |
| Test mAP@50:95 | undefined (0 predictions) | 0.998 |
| Test mAP@50 | undefined | 1.000 |
| AP — gear | undefined | 0.995 |
| AP — bolt | undefined | 1.000 |

![The fine-tuned model correctly draws a box labeled "gear 0.96" around the gear and "bolt 0.94" around the bolt in the same validation image the baseline scored zero on](assets/gearbolt-after-finetune.jpg)

### Is 100% mAP overfitting?

A near-perfect score on held-out validation/test data is not, by itself, the
overfitting this course has warned about since lesson 1.1 — classic
overfitting is a **train/test divergence** (this lesson's own FNN got
*worse* on test data after epoch 137 even as training loss kept falling),
and nothing here shows that pattern. What it *does* reflect is that this
task is genuinely easy for the reasons above: two geometrically unambiguous
shapes, a pretrained backbone that already sees edges and shapes well, and —
the part worth sitting with — **validation images drawn from the exact same
generator, same size range, and same background style as the training
images**. That's a much narrower gap to bridge than this lesson's
Fashion-MNIST classifier, where visually similar classes capped real
accuracy at 88%. A 1.0 ceiling also means the metric has no headroom left to
reveal overfitting even if it existed at the loss level. What this result
genuinely does **not** tell you is whether this model would detect a real
photograph of an actual gear or bolt — it has only ever seen this one
narrow, synthetic rendering style, and that domain gap is a separate problem
from overfitting, worth naming explicitly rather than let a clean 100%
number quietly imply "solved."

## Diagrams and schemes

Eleven diagrams/images are embedded above, in the order they support the text:

1. The end-to-end forecasting pipeline — load, split, scale, define the
   network, train for 150 epochs, evaluate, compare against lesson 1.3's
   table.
2. The two result tables — the epoch-by-epoch train/test MSE and gap
   (showing overfitting emerge in real numbers), and the four-model
   comparison table extending lesson 1.3's.
3. The end-to-end classification pipeline — load and normalize,
   convolution/pooling stack, flatten, feedforward classifier head,
   cross-entropy loss (softmax applied internally), Adam update.
4. The layer-by-layer shape trace through the CNN, from the raw 1×28×28
   image to the final 10-class output — lesson 2.2's practical task 8,
   run on a real trained network.
5. The two result tables — parameter counts and accuracy for the baseline
   vs. the CNN, and the top confused class pairs from the confusion
   matrix.
6. The detection output diagram — one image in, multiple labeled boxes with
   confidence out, contrasted with this lesson's single class output from
   the CNN classification part.
7. The classic-YOLO-vs-NMS-free flowchart, showing where hand-written
   post-processing sat in the older pipeline and what replaces it.
8. [`assets/pretrained-detection-demo.jpg`](assets/pretrained-detection-demo.jpg) —
   the pretrained model's real, correct detections on the COCO demo photo.
9. [`assets/gearbolt-dataset-sample.jpg`](assets/gearbolt-dataset-sample.jpg) —
   one generated training image with its real COCO-format boxes drawn on top.
10. [`assets/gearbolt-before-finetune.jpg`](assets/gearbolt-before-finetune.jpg) —
    the zero-shot baseline: no boxes at all on a custom-class image.
11. [`assets/gearbolt-after-finetune.jpg`](assets/gearbolt-after-finetune.jpg) —
    the same image after fine-tuning: both objects correctly boxed and labeled.

## External links

- [PyTorch: Build the Neural Network](https://pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html) —
  the official tutorial for `nn.Module` and `nn.Sequential`, the exact
  pattern used to define the network above.
- [PyTorch: `torch.utils.data.DataLoader`](https://pytorch.org/docs/stable/data.html) —
  the official reference for `Dataset`/`DataLoader` and mini-batching,
  covering the `batch_size` and `shuffle` behavior used in this lesson's
  training loops.
- [PyTorch: `torch.optim.Adam`](https://pytorch.org/docs/stable/generated/torch.optim.Adam.html) —
  the optimizer used throughout; its docs also document the
  `weight_decay` parameter relevant to this lesson's independent study.
- [PyTorch: `torch.nn.Dropout`](https://pytorch.org/docs/stable/generated/torch.nn.Dropout.html) —
  the layer implementing dropout regularization, for the independent study
  below.
- [Srivastava et al., "Dropout: A Simple Way to Prevent Neural Networks from Overfitting" (2014)](https://jmlr.org/papers/v15/srivastava14a.html) —
  the original paper introducing dropout, a primary source for this
  lesson's independent study.
- [`torchvision.datasets.FashionMNIST`](https://pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html) —
  the official reference for the dataset loader used in this lesson's
  image-classification part.
- [Xiao, Rasul & Vollgraf, "Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms" (2017)](https://arxiv.org/abs/1708.07747) —
  the original paper introducing the dataset as a harder drop-in
  replacement for MNIST, with baseline results to compare your own numbers
  against.
- [PyTorch: `torch.nn.CrossEntropyLoss`](https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) —
  the official reference confirming that it expects raw logits, the exact
  gotcha covered above.
- [PyTorch: Illustration of transforms](https://pytorch.org/vision/stable/auto_examples/transforms/plot_transforms_illustrations.html) —
  a visual reference for `torchvision.transforms`' augmentation options
  (random flips, rotations, crops), the primary tool for this lesson's
  independent study.
- [scikit-learn: `confusion_matrix`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html) —
  the function used in practical task 8, extending lesson 1.2's binary
  confusion matrix to this lesson's 10 classes.
- [RF-DETR — official GitHub repository (Roboflow)](https://github.com/roboflow/rf-detr) —
  the model used throughout this lesson's object-detection part:
  architecture notes, all available variants (Nano through 2x-Large), and
  the training API this lesson's code calls directly.
- [Carion et al., "End-to-End Object Detection with Transformers" (DETR, 2020)](https://arxiv.org/abs/2005.12872) —
  the original paper introducing the bipartite-matching, NMS-free approach
  RF-DETR's detection head descends from.
- [Ultralytics YOLO26 documentation](https://docs.ultralytics.com/) —
  official docs for the other detector named in this lesson's official
  scope; its release notes are this lesson's independent-study primary
  source for comparing against RF-DETR.
- [COCO dataset — detection evaluation](https://cocodataset.org/#detection-eval) —
  the official, primary-source definition of AP, mAP@50, and mAP@50:95 used
  throughout this lesson's metrics section.
- [Roboflow Annotate](https://roboflow.com/annotate),
  [CVAT](https://www.cvat.ai/), and
  [LabelImg](https://github.com/HumanSignal/labelImg) — three real
  manual-labeling tools for producing COCO/YOLO-format annotations on actual
  photographs, the step this lesson's dataset generator deliberately
  sidesteps for reproducibility.
- [Roboflow Universe](https://universe.roboflow.com/) — a public library of
  thousands of pre-labeled COCO-format datasets across real-world domains,
  useful for the independent study below and for the course project's
  computer-vision theme category.

## Independent study

Combating overfitting: regularization, dropout, early stopping. Data
augmentation to improve generalization. A survey of modern object detectors
(RF-DETR, YOLO26, YOLO-World) and their versions.

**Combating overfitting: regularization, dropout, early stopping.**
Concretely: starting from this lesson's exact forecasting training loop and
dataset, implement and compare **all three** of the following against this
lesson's baseline result (test MSE 0.300 at epoch 150, best checkpoint
0.270 at epoch 137):

1. **Early stopping.** Track the test MSE every epoch (as you already did
   in practical task 2), keep a copy of the model's weights whenever test
   MSE hits a new best, and stop training once it hasn't improved for, say,
   15 consecutive epochs. Report the epoch it stopped at and that epoch's
   test MSE.
2. **Dropout.** Add `nn.Dropout(0.2)` after each `ReLU` in the network and
   retrain for the full 150 epochs. Does the train/test gap in your new
   loss table close compared to today's table?
3. **Weight decay.** Retrain with `torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)`
   instead of the plain optimizer, and compare its final test MSE to
   today's.

Write a short (about one page) comparison: which of the three techniques
produced the best test MSE, whether combining them (e.g., dropout *and*
early stopping together) does better than any one alone, and whether any
of today's three results actually closes the gap to gradient boosting's
0.22.

**Data augmentation to improve model generalization.** Concretely: add
random augmentations to the *training* transform only (never the test set —
the same rule lesson 1.3's independent study gave for SMOTE, for the same
reason: the test set must reflect real, unaltered data):

```python
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor()
])
```

Retrain the CNN for the same 5 epochs with this augmented training set
(keep the test set exactly as before), and write a short (about half a
page) comparison against this lesson's 88.48% baseline:

1. Did augmentation improve, hurt, or barely change test accuracy after
   only 5 epochs? (Augmentation often costs accuracy *early* in training,
   since the network sees a harder, more varied training set, and pays off
   more over longer training runs — check whether that shows up here.)
2. `RandomHorizontalFlip` makes sense for clothing (a mirrored sweater is
   still a sweater) — name one image classification task from lesson
   1.1's landscape table where horizontally flipping the input would
   change its correct label, and explain why blindly applying the same
   augmentation recipe everywhere is a mistake.
3. Fashion-MNIST already has 60,000 training images. Would you expect
   augmentation to help *more* or *less* on a dataset with only 600
   training images per class instead of 6,000? Justify your answer.

**A survey of modern object detectors (RF-DETR, YOLO26, YOLO-World) and
their versions.** Concretely: read the model cards / release notes for
RF-DETR's size variants (Nano through 2x-Large, on its GitHub page above)
and for the current Ultralytics YOLO26 release, and build a short
comparison table covering, for each: parameter count, reported COCO mAP,
and reported inference speed. Then read about **YOLO-World** (linked from
the Ultralytics docs) — a detector that accepts an open-ended text prompt
naming the class to find (e.g., "find every orange traffic cone"), with
**no fine-tuning step at all**. Write a short (about half a page)
reflection:

1. Given this lesson's dataset (`gear`, `bolt`), would a prompt-based,
   zero-shot approach like YOLO-World likely work as well as the fine-tuned
   model above, worse, or better — and why? (Hint: think about how visually
   distinctive "gear" and "bolt" are as *words*, versus how visually distinct
   they are as *pixels*.)
2. Name one real deployment scenario where YOLO-World's "no labeled data
   needed" property matters more than this lesson's fine-tuned model's
   higher expected accuracy on its specific two classes, and one scenario
   where the opposite is true.

## Review questions

1. Why did this lesson's neural network need feature scaling before
   training, when lesson 1.3's linear regression and gradient boosting
   models did not? Connect your answer to lesson 2.2's loss landscape.
2. Using this lesson's own loss table, explain what a widening gap between
   train MSE and test MSE indicates, and state which epoch actually
   produced the best test performance.
3. The feedforward network beat linear regression by a wide margin but
   lost to gradient boosting on this dataset. What does that suggest about
   choosing between neural networks and tree-based ensembles for a
   tabular-data problem, versus an image or text problem?
4. What does the `DataLoader`'s `batch_size` parameter control, and how
   does it relate to lesson 2.2's distinction between full-batch and
   mini-batch gradient descent?
5. Name two of this lesson's three overfitting-fighting techniques and
   explain, in your own words, what each one changes about training.
6. Why does image classification use cross-entropy loss with a
   softmax-equivalent output layer rather than the MSE from this lesson's
   earlier regression task?
7. Trace the tensor shape from the raw 28×28 input to the flattened vector
   fed into this lesson's classifier head, using lesson 2.2's output-size
   formula at each convolution and pooling step.
8. Using this lesson's own numbers, was the convolutional network's added
   architecture worth it compared to the plain feedforward baseline —
   answer with both the accuracy difference and the parameter-count
   difference, not just one of them.
9. Name two specific clothing classes this lesson's CNN confused most
   often, and explain why that confusion makes visual sense at 28×28
   resolution.
10. What does PyTorch's `nn.CrossEntropyLoss` expect as its input, and what
    would go wrong — silently, not as a crash — if you applied `softmax`
    to your network's output before passing it to that loss function?
11. What extra output does object detection require beyond the class label
    this lesson's classifier produced, and why does that require a
    different kind of architecture rather than just a classifier with more
    outputs?
12. Define IoU in your own words, and explain why a detection needs to clear
    both a class-match *and* an IoU threshold to count as a true positive.
13. This lesson's model scored an AP of 0.827 for "gear" after one epoch but
    an F1 of 0.000 at the same point. Explain how both can be true at once,
    and what it tells you about the difference between a ranking metric and
    a fixed-threshold metric.
14. Why does RF-DETR not need non-maximum suppression, in contrast to a
    classic anchor-based detector? Name the mechanism responsible.
15. This lesson's fine-tuned model reached close to 100% mAP on its
    validation and test sets. Explain why that number, by itself, does not
    tell you whether the model would work on a real photograph of an actual
    gear or bolt.
