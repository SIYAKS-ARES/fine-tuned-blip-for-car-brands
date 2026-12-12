# Fine-Tuned BLIP for Car Brand Recognition

Fine-tuned BLIP vision-language model (`Salesforce/blip-image-captioning-base`) for recognizing 33 car brands from images via caption generation, trained with the Hugging Face `Trainer` on Apple Silicon (M3, MPS).

- **Hugging Face Model:** [SIYAKSARES/fine-tuned-blip-for-car-brands](https://huggingface.co/SIYAKSARES/fine-tuned-blip-for-car-brands)
- **Detailed Documentation:** [docs/README.md](./docs/README.md) | [docs/RESULTS.md](./docs/RESULTS.md)

## Results

All evaluation figures below are backed by artifacts in this repository:

| Metric | Value | Source |
|---|---|---|
| Dataset | 16,467 images, 33 car brands | [docs/README.md](./docs/README.md) |
| Validation accuracy | **81.09%** (2,007 / 2,475) | [docs/RESULTS.md](./docs/RESULTS.md) |
| Test accuracy | **79.68%** (1,972 / 2,475) | [results/evaluation_predictions_test_split.csv](./results/evaluation_predictions_test_split.csv), [results/evaluation_summary_test_split.md](./results/evaluation_summary_test_split.md) |
| Training hardware & time | Apple M3 (MPS), 77.5 min | [docs/RESULTS.md](./docs/RESULTS.md) |
| Gradient accumulation | 8 steps | [scripts/finetune_cars.py](./scripts/finetune_cars.py) |

Note: `docs/README.md` writes 1,971 correct test predictions; recomputing directly from `results/evaluation_predictions_test_split.csv` gives 1,972 / 2,475. Both round to **79.68%**.

## Quick Usage (Hugging Face Hub)

```python
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

model_id = "SIYAKSARES/fine-tuned-blip-for-car-brands"
processor = BlipProcessor.from_pretrained(model_id)
model = BlipForConditionalGeneration.from_pretrained(model_id)

image = Image.open("your_test_image.jpg").convert("RGB")
inputs = processor(images=image, return_tensors="pt")
generated_ids = model.generate(**inputs, num_beams=3, max_new_tokens=16)
caption = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
print("Generated caption:", caption)
```

## Repository Structure

```text
fine-tuned-blip-for-car-brands/
├── scripts/
│   ├── finetune_cars.py                         # Training script (HF Trainer, MPS, grad accum = 8)
│   └── evaluate_model.py                        # Evaluation and classification report script
├── results/
│   ├── evaluation_summary_test_split.md         # Per-brand precision/recall/F1 (2,475 test images)
│   ├── evaluation_predictions_test_split.csv    # Raw per-sample test predictions
│   └── confusion_matrix_test_split.png          # Test split confusion matrix
├── docs/
│   ├── README.md                                # Turkish guide and setup notes
│   └── RESULTS.md                               # Detailed training and performance report
├── examples/                                    # Inference examples
├── requirements.txt
└── LICENSE                                      # MIT License
```

## License

Licensed under the [MIT License](./LICENSE).
