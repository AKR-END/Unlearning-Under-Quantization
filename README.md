# Does Quantization Undo Machine Unlearning?

After a ResNet-18 is trained to forget the CIFAR-10 cat class, does rounding its weights change what it predicts? This experiment tracks accuracy on the forgotten class and the nine retained classes separately.

## Experimental design

| Variant | What changes |
| --- | --- |
| Base | Reference model trained on all ten classes |
| Gradient ascent | Increases loss on examples from the class to forget |
| Gradient ascent with retention | Adds a constraint to preserve performance on retained examples |

[The implementation](part1.py) rounds and rescales weights per output channel, using eight bits by default. The comparison measures prediction changes after simulated quantization. It does not measure integer inference speed.

## Reproduce

Set `DATA_DIR` and `SAVE_DIR` in `part1.py` before execution. Use a clean output directory for an independent run, since the script can reuse a saved base model.

```bash
python -m pip install -r requirements.txt
python part1.py
```

Inspect the unlearning trajectory, comparison chart and retention tradeoff plot in `SAVE_DIR`. Compare each variant before and after rounding, including the unchanged base model. Class accuracy alone cannot establish deletion of individual training examples.

[Assignment brief](docs/problems.pdf)
