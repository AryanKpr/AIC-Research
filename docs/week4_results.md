# Week 4: how many predictions each fault changes, and which ones

**Questions.** How often does a fault change a few predictions, and how often many? How much of the
"at least one changed" rate comes from test images the network is nearly undecided about? Does the
effect of a bit-12 or bit-13 flip depend on whether the stored bit was 0 or 1?

**Short answer.** Counting any changed prediction makes bits 12, 13 and 14 look equally harmful on
CIFAR-10 (94–96% of faults). Counting at least 10 separates them: 91%, 71% and 43% for bits 14, 12
and 13. The lowest mantissa bits (0–4) never change 10 or more predictions, and everything they do
change comes from 11 (CIFAR-10) or 14 (Fashion-MNIST) near-tied images. Bits 12 and 13 do most of
their damage when the stored bit is 0, because the flip then makes the weight larger.

All tables with 95% Wilson intervals are in [week4_tables_run3.md](week4_tables_run3.md).

---

## 1. What was run

Both week 3 campaigns were repeated as `run3`, with the same frozen networks and the same faults:
7 layers × 100 weights × 16 bits = 11,200 single-bit FP16 faults per dataset. The fault model is in
[week3_vgg_results.md](week3_vgg_results.md). New in `run3`: for every fault, the indices of the
test images whose prediction changed, and the class each one changed to
(`logs/flips_vgg_<dataset>_run3.npz`, format described in `src/flips.py`).

**Definitions**
- **SDC ≥ N:** all outputs are finite and at least N of the 10,000 predictions changed.
- **Non-finite:** at least one output is inf or NaN. Counted separately, not as SDC.
- **Borderline image:** a test image whose two highest fault-free class scores are almost equal. The
  **gap** is the difference between those two scores.

## 2. Accuracy alone hides changes

| | CIFAR-10 | Fashion-MNIST |
|---|---|---|
| SDC faults | 7,135 | 4,513 |
| of these, accuracy exactly unchanged | 1,242 (17%) | 1,151 (26%) |
| most predictions changed with accuracy unchanged | 199 | 101 |

Accuracy stays the same when as many images go from wrong to right as from right to wrong, or when
a wrong prediction changes to another wrong class.

## 3. Graded SDC rates per bit

Share of faults in %, all layers pooled, 700 faults per bit. "Without 5" is SDC ≥ 1 with the five
images of smallest gap left out.

| | | CIFAR-10 | | | | Fashion-MNIST | | | |
|---|---|---|---|---|---|---|---|---|---|
| **Bit** | **Field** | **≥ 1** | **without 5** | **≥ 10** | **≥ 100** | **≥ 1** | **without 5** | **≥ 10** | **≥ 100** |
| 15 | sign | 92.6 | 86.1 | 46.6 | 6.6 | 76.1 | 64.7 | 28.4 | 4.0 |
| 14 | exponent | 96.0 | 96.0 | 91.1 | 72.0 | 96.4 | 95.4 | 91.7 | 59.9 |
| 13 | exponent | 94.4 | 88.1 | 42.6 | 6.1 | 80.9 | 68.3 | 32.4 | 4.3 |
| 12 | exponent | 94.9 | 91.0 | 71.4 | 21.6 | 82.4 | 76.7 | 59.3 | 11.6 |
| 11 | exponent | 90.9 | 84.7 | 37.3 | 8.6 | 73.9 | 62.3 | 23.9 | 5.7 |
| 10 | exponent | 86.3 | 77.1 | 24.4 | 0.3 | 60.6 | 44.7 | 15.3 | 1.0 |
| 9 | mantissa | 77.7 | 65.0 | 13.7 | 0.0 | 48.7 | 33.0 | 9.3 | 0.4 |
| 8 | mantissa | 68.7 | 54.0 | 7.9 | 0.0 | 38.3 | 22.7 | 5.1 | 0.0 |
| 7 | mantissa | 60.1 | 45.9 | 3.7 | 0.0 | 28.6 | 14.6 | 2.9 | 0.0 |
| 6 | mantissa | 56.6 | 41.3 | 0.7 | 0.0 | 19.9 | 8.9 | 0.7 | 0.0 |
| 5 | mantissa | 46.1 | 30.7 | 0.1 | 0.0 | 12.4 | 4.4 | 0.1 | 0.0 |
| 4 | mantissa | 41.3 | 27.6 | 0.0 | 0.0 | 10.1 | 3.0 | 0.0 | 0.0 |
| 3 | mantissa | 36.0 | 24.3 | 0.0 | 0.0 | 5.3 | 1.3 | 0.0 | 0.0 |
| 2 | mantissa | 30.7 | 19.0 | 0.0 | 0.0 | 5.4 | 0.4 | 0.0 | 0.0 |
| 1 | mantissa | 25.7 | 16.6 | 0.0 | 0.0 | 2.9 | 0.1 | 0.0 | 0.0 |
| 0 | mantissa | 21.3 | 14.7 | 0.0 | 0.0 | 2.9 | 0.0 | 0.0 | 0.0 |

Bit 14 is the only bit with non-finite faults: 28 of 700 (4.0%) on CIFAR-10 and 21 of 700 (3.0%) on
Fashion-MNIST.

![Graded SDC rates per bit](../figures/vgg_graded_run3.png)

- **Bit 14 does by far the most damage.** It changes at least 100 predictions in 72% (CIFAR-10) and
  60% (Fashion-MNIST) of faults.
- **Bit 12 is clearly worse than bit 13.** At ≥ 10 it is 71% against 43% on CIFAR-10 and 59% against
  32% on Fashion-MNIST. At ≥ 1 the two are almost equal.
- **Mantissa bits rarely do large damage.** Bits 0–4 never change 10 or more predictions. Bit 9, the
  highest mantissa bit, does so in 14% and 9% of faults.

## 4. The low-bit SDCs come from a few near-tied images

| Bits 0–4 | CIFAR-10 | Fashion-MNIST |
|---|---|---|
| SDC faults | 1,085 of 3,500 | 186 of 3,500 |
| Changed predictions in total | 1,592 | 261 |
| **Different images involved** | **11** | **14** |
| Largest gap among them | 0.016 | 0.020 |
| Median gap of all test images | 5.74 | 7.75 |

This confirms the week 3 explanation directly: a tiny weight change only flips images that were
almost tied already.

**Leaving out five images is enough on Fashion-MNIST but not on CIFAR-10.** At bit 0 the rate falls
from 2.9% to 0% on Fashion-MNIST, but only from 21.3% to 14.7% on CIFAR-10. The whole CIFAR-10
remainder at bit 0 is one image, number 9817 (a correctly classified truck). Its gap is 0.0078 and
seven images share that value in ranks 7 to 13, so a cut at five misses it. Leaving out every image
with a gap below 0.01 instead removes 13 images on CIFAR-10 and 9 on Fashion-MNIST, and brings bits
0–2 to 0% on both datasets and bit 3 to at most 0.1%.

## 5. Exponent bits of the stored weights

- **Bit 14 is 0 in every weight** of both networks, so every bit-14 flip multiplies the weight by
  65,536.
- **Bit 13 is 1** in 74.4% (CIFAR-10) and 62.8% (Fashion-MNIST) of all weights, and **bit 12 is 1**
  in 25.7% and 35.2%. In conv2–conv5 the contrast is stronger: 77–90% for bit 13 and 13–21% for
  bit 12.
- **The largest weight** is 1.220 on CIFAR-10 and 0.839 on Fashion-MNIST, both in fc. Only three
  weights reach 1, all in fc on CIFAR-10.
- **No sampled weight reached 1** (largest 0.987 and 0.796). A bit-14 flip gives inf directly only
  from 1 upwards, so every non-finite fault here came from an overflow later in the network.

Values for each layer are in [week4_tables_run3.md](week4_tables_run3.md), section 2.

## 6. Bits 12 and 13, split by the stored bit

Stored 0: the flip multiplies the weight (×256 for bit 13, ×16 for bit 12). Stored 1: it divides the
weight by the same factor. Neither bit caused a non-finite fault.

| Dataset | Bit | Stored bit | Faults | Masked | SDC ≥ 1 | SDC ≥ 10 | SDC ≥ 100 |
|---|---|---|---|---|---|---|---|
| CIFAR-10 | 13 | 0 (grows) | 89 | 1.1% | 98.9% | **82.0%** | 28.1% |
| CIFAR-10 | 13 | 1 (shrinks) | 611 | 6.2% | 93.8% | **36.8%** | 2.9% |
| CIFAR-10 | 12 | 0 (grows) | 478 | 1.5% | 98.5% | **83.7%** | 28.0% |
| CIFAR-10 | 12 | 1 (shrinks) | 222 | 13.1% | 86.9% | **45.0%** | 7.7% |
| Fashion-MNIST | 13 | 0 (grows) | 132 | 5.3% | 94.7% | **70.5%** | 14.4% |
| Fashion-MNIST | 13 | 1 (shrinks) | 568 | 22.4% | 77.6% | **23.6%** | 1.9% |
| Fashion-MNIST | 12 | 0 (grows) | 479 | 3.3% | 96.7% | **74.1%** | 15.0% |
| Fashion-MNIST | 12 | 1 (shrinks) | 221 | 48.4% | 51.6% | **27.1%** | 4.1% |

- **Growing is worse than shrinking,** for both bits and both datasets.
- **This explains why bit 12 is worse than bit 13.** Among the sampled weights, a flip grows the
  weight in 68% of bit-12 faults but only 13% (CIFAR-10) and 19% (Fashion-MNIST) of bit-13 faults.
- **Shrinking is not harmless.** Dividing a weight by 256 almost removes it, and that still changes
  10 or more predictions in 24–37% of bit-13 faults. In conv1 it does so in over 90%.
- **The pooled rows mix layers.** The bits have different layer mixes in each row, and conv6 supplies
  over a third of the stored-0 bit-13 faults. Some per-layer groups have fewer than 10 faults, so
  only the pooled comparison is firm.

## 7. How repeatable are the rates?

`run3` used the same faults, weights, GPU type (Tesla T4) and library versions as the November
`run1`, but a different Colab session. The results are close, not identical:

| `run1` against `run3` | CIFAR-10 | Fashion-MNIST |
|---|---|---|
| Fault-free FP16 accuracy | 89.37% / 89.36% | 93.76% / 93.76% |
| Faults with a different outcome class | 1,241 of 11,200 | 265 of 11,200 |
| Largest difference in changed predictions for one fault | 3 | 3 |
| Largest difference in SDC ≥ 1 for one bit | **10.1 points** | 2.4 points |
| Largest difference in SDC ≥ 10 for one bit | 0.9 points | 0.1 points |
| Largest difference in SDC ≥ 100 for one bit | 0.1 points | 0.1 points |

- **The campaign code is not the cause.** The week 3 script, rerun in the `run3` session, gave the
  same changed counts as `run3` on all 1,343 faults compared (all in conv1, CIFAR-10).
- **The exact cause is unknown.** `run1` did not record the GPU driver or CPU. The `run3` session had
  driver 580.82.07 and an Intel Xeon at 2.00 GHz.
- **SDC ≥ 1 depends on the session,** because it depends on the near-tied images. The difference is
  larger than the Wilson intervals, which cover only the sampling of faults.
- **SDC ≥ 10 and ≥ 100 are stable** and are the safer rates to compare.

## 8. Limitations

- One trained network per dataset, single-bit faults, convolution and linear weights only.
- Equal sampling per layer: pooled rates describe a typical layer, not the risk to the whole network.
- The thresholds 10 and 100 and the five excluded images are choices, not natural limits.
- The session effect was seen with two sessions, so its full size is not known.

## 9. Open questions

1. Should borderline images be left out by count (five) or by gap (for example below 0.01)?
2. Should SDC ≥ 10 be the main rate, since it is stable between sessions?
3. Should non-finite faults count in the SDC ≥ N rates? All 49 of them changed or invalidated at
   least 100 predictions, so including them would raise bit 14 at ≥ 100 from 72.0% to 76.0% on
   CIFAR-10 and from 59.9% to 62.9% on Fashion-MNIST. No other bit would change.

## 10. Reproduce

```bash
python src/check_cnn.py                       # both weight files must say "SHA ok"
python src/campaign_cnn.py vgg cifar10 run4   # a new tag: finished campaigns are never overwritten
python src/campaign_cnn.py vgg fmnist run4
python src/analyze_week4.py run3              # tables and figure from the saved logs, no GPU needed
```

Notebook: `notebooks/week4_changed_images.ipynb`.
