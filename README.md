# HybridNet: Gated Fusion of CNN and LSTM Features for CIFAR-10

HybridNet is a personal project that tests whether an image classifier gains anything from combining two views of the same convolutional features: a global average of the feature map, and a sequence of spatial patches read by a recurrent network. A small gating network learns, for each image, how much weight to give each view before classification. The model is built in TensorFlow/Keras and trained on CIFAR-10. In the one recorded run, it reached 72.54% accuracy on the CIFAR-10 test set after five epochs, before training was stopped during epoch 8 of a planned 25.

## Contents

1. [Motivation](#motivation)
2. [Data](#data)
3. [Model](#model)
4. [Training](#training)
5. [Results](#results)
6. [Limitations](#limitations)
7. [Running the notebook](#running-the-notebook)
8. [Further work](#further-work)

## Motivation

Global average pooling summarises a convolutional feature map into a single vector, which discards where in the image each feature appeared. Reading the feature map as a sequence of patches with a recurrent network keeps some of that spatial arrangement. Simply concatenating the two vectors fixes their relative importance for every image. HybridNet instead computes a per-image weighting, so the classifier can rely more on one view or the other depending on the input.

## Data

CIFAR-10 contains 60,000 colour images of 32 × 32 pixels in ten classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck.

| Split | Images |
| :--- | ---: |
| Training | 50,000 |
| Test | 10,000 |

Pixel values are scaled to [0, 1] and labels are one-hot encoded. The training set is shuffled with a buffer of 10,000 and seed 42, and both sets are batched in groups of 128. Augmentation layers at the start of the model apply a random horizontal flip, a random rotation of up to 10% of a full turn (±36°), and a random zoom of up to 10%. Keras applies these layers only during training.

## Model

The network has 3,058,124 parameters, of which 3,054,796 are trainable.

```text
Input 32 × 32 × 3 → augmentation
│
├─ CNN encoder
│    Block 1: Conv 64 → BN → Conv 64 → BN → MaxPool    → 16 × 16 × 64
│    Block 2: Conv 128 → BN → Conv 128 → BN → MaxPool  → 8 × 8 × 128
│    Block 3: Conv 256 → BN → Conv 256 → BN            → 8 × 8 × 256
│
├─ Global branch:  global average pooling → 256 → Dense 256 (ReLU)
│
├─ Patch branch:   split 8 × 8 map into 4 patches of 4 × 4 × 256
│                  → Dense 256 per patch → bidirectional LSTM (128 per direction)
│                  → Dense 256 (ReLU)
│
├─ Gate:           concatenate both 256-d vectors → Dense 128 (ReLU)
│                  → Dense 2 (softmax) = [w_cnn, w_lstm]
│
├─ Fusion:         w_cnn · global + w_lstm · patch
│
└─ Head:           Dense 512 → BN → Dropout 0.4 → Dense 256 → BN → Dropout 0.3
                   → Dense 10 (softmax)
```

All convolutions use 3 × 3 kernels, same padding, and ReLU. The two gate weights are produced by a softmax, so they are positive and sum to one for every image. The fused vector is therefore a convex combination of the two branch outputs.

With a patch size of 4 on an 8 × 8 feature map, the LSTM reads a sequence of only four patches, arranged as a 2 × 2 grid. The recurrent branch therefore models the relationship between four image quadrants.

## Training

| Setting | Value |
| :--- | :--- |
| Optimiser | Adam, learning rate 1 × 10⁻³ |
| Loss | Categorical cross-entropy |
| Batch size | 128 (391 steps per epoch) |
| Planned epochs | 25 |
| Checkpoint | Best validation accuracy, saved to `hybridnet_best.h5` |
| Learning-rate schedule | Halve after 3 epochs without improvement in validation loss |
| Early stopping | After 8 epochs without improvement in validation accuracy, restoring the best weights |

The notebook uses the CIFAR-10 test set as its validation set, so the callbacks above select and stop on test-set performance (see [Limitations](#limitations)).

## Results

The recorded run used TensorFlow 2.19.0 with no GPU available, so each epoch took about 30 minutes (roughly 4.5 s per step). Training was interrupted 49 steps into epoch 8. The learning rate stayed at 1 × 10⁻³ throughout.

| Epoch | Training accuracy | Training loss | Test accuracy | Test loss |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 28.69% | 2.143 | 20.26% | 2.400 |
| 2 | 48.19% | 1.441 | 60.29% | 1.121 |
| 3 | 59.03% | 1.158 | 48.79% | 1.645 |
| 4 | 65.68% | 0.982 | 64.56% | 1.095 |
| 5 | 70.43% | 0.860 | **72.54%** | **0.827** |
| 6 | 73.76% | 0.768 | 70.91% | 0.896 |
| 7 | 75.59% | 0.707 | 72.36% | 0.857 |

The best test accuracy, 72.54%, came at epoch 5, and the saved checkpoint holds those weights. Test accuracy swung widely in the first three epochs, falling from 60.29% to 48.79% between epochs 2 and 3, before settling above 70% from epoch 5. Training accuracy was still rising when the run stopped, so the model had not converged.

## Limitations

- The run covers 7 of 25 planned epochs, so the reported accuracy describes an early stage of training, not the model's final performance.
- The evaluation cell, which plots learning curves and prints a confusion matrix and per-class report, was not run, so no per-class results are available.
- The test set doubles as the validation set. The checkpoint, learning-rate schedule, and early stopping all react to test-set scores, which makes the reported test accuracy optimistic. A held-out validation split from the training data would give an unbiased estimate.
- There is no baseline. Without the same CNN trained on its own, or with simple concatenation instead of the gate, the run cannot show whether the LSTM branch or the gating improves accuracy.
- The learned gate weights were never inspected, so it is unknown whether the gate varies between images or settles on a near-constant split.
- The model is trained once with one seed, so the variation between runs is unknown.
- `hybridnet_best.h5` uses the legacy HDF5 format, which Keras warns about. The native `.keras` format is the current recommendation.

## Running the notebook

The notebook is written for Google Colab.

1. Open `HybridNet_CIFAR10_TF.ipynb` in Colab.
2. Choose Runtime → Change runtime type → GPU. The recorded run had no GPU, which is why each epoch took about 30 minutes.
3. Run all cells. The dataset downloads automatically.

To run it locally, install TensorFlow 2.x, NumPy, Matplotlib, and scikit-learn. Training length is set by `EPOCHS` in the configuration cell.

## Further work

- Complete the full 25-epoch run with a separate validation split, then evaluate once on the test set.
- Train a CNN-only model and a concatenation model under the same settings, to measure what the patch branch and the gate each contribute.
- Record the gate weights on the test set to see how they vary across images and classes.
- Try AdamW with weight decay, a transformer encoder in place of the LSTM, and self-supervised pretraining such as BYOL or DINO, as the notebook suggests.
# HybridNet_CIFAR10_TF
