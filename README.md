# Tying Up Loose Ends

**William Fei · Columbia University · Deep Learning for Computer Vision**

Can a vision model follow a strand through more crossings than it saw during training? We introduce **StrandBench**, a visual reasoning benchmark that asks whether two marked points lie on the same strand. We train models on drawings with up to four strands and three crossings, then test how well they generalize to an extra crossing or an extra strand.

Across twelve architectures, models whose internal representations distinguished strands more clearly on familiar drawings tended to generalize better to more complex ones. This relationship was stronger for an extra crossing than for an extra strand.

![Same points, different connections after one extra crossing](example.png)

The red dots stay fixed. One extra crossing changes the answer.

## What helped models generalize?

We compared convolutional networks, recurrent networks and vision transformers at similar inference cost. For the vision transformer below, **local bias** favors nearby patches in attention. **Point-pair supervision** encourages similar features for points on the same strand and dissimilar features for points on different strands.

| Vision transformer | Familiar counts | Four crossings | Five strands |
| --- | ---: | ---: | ---: |
| Standard | 50.0% | 48.6% | 49.9% |
| Local bias only | 98.0% | 59.9% | 81.0% |
| Point-pair supervision only | 97.7% | 55.3% | 78.2% |
| Local bias + point-pair supervision | 99.8% | **91.5%** | 79.7% |

All four variants use learned absolute positions. Each score is the mean accuracy over three training seeds on previously unseen drawings. Either change alone reached about 98% accuracy on familiar counts. Combining them raised four-crossing accuracy to 91.5%, but gave no comparable gain on five strands.

In a separate 100-epoch experiment, we encouraged features to cluster around each strand’s mean. Four-crossing accuracy rose from 54.5% with binary supervision alone to 72.6% with this loss at block 3 and 75.3% at the final output. Both placements helped in all three runs. Which one worked better varied by seed.

## Run the demo

The demo generates two drawings and runs a trained Local ViT on a CPU. The checkpoint is included. No dataset download or training is required. These commands use Python 3.12 on macOS or Linux.

```bash
git clone https://github.com/billenert/tying-up-loose-ends.git
cd tying-up-loose-ends
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

Open `prediction.png` to see the model’s predictions below the drawings. The green line traces the true path from the left dot. The model receives only the grayscale image and the two coordinates. The terminal prints the score, prediction and correct answer for each drawing.

The example above shows a successful prediction change on a held-out pair (drawing seed 34400181, checkpoint seed 2115).

- Run `python demo.py --show` for the interactive walkthrough. Press Space to advance or the left arrow to go back.
- Run `python demo.py --seed 34400376 --strands 3 --output another.png` to see a case where the trained model misses the extra crossing.

## Check the results

Run these commands from the repository root after installing the dependencies above.

| Command | What it checks |
| --- | --- |
| `python research/smoke.py` | Generator, all 12 architectures and training losses on a small CPU batch |
| `python research/evaluate.py --all-stages` | Predictions and layer-by-layer clustering for the included checkpoint |
| `python research/verify.py` | Benchmark scores, correlations and centroid experiments from archived results |

The [research guide](research/README.md) covers training, evaluation, the other synthetic tasks and the COCO experiments on whether two points belong to the same person. The repository includes one trained checkpoint and compact results for the other trials. The original COCO photographs are available separately.
