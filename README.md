# Images to Story: Multimodal Narrative Generation

Turn a sequence of photos into a short, coherent story.

**Input:** a set of images in order → **Output:** a story that connects them.

The project uses a **cascaded two-model architecture**: one model *sees* and the other *imagines*.

```
 images ──► ViT encoder ──► GPT-2 decoder ──► captions ──► prompt ──► GPT-2 (storyteller) ──► story
            └──────── image captioning ────────┘                    └──── text generation ────┘
```

## How it works

| Stage | Model | Role |
|---|---|---|
| Vision encoder | ViT (Vision Transformer) | Splits each image into patches and extracts visual features |
| Caption decoder | GPT-2 (fine-tuned, `nlpconnect/vit-gpt2-image-captioning`) | Turns the visual features into a one-sentence caption |
| Storyteller | GPT-2 (base) | Takes the ordered captions as a prompt and generates a 250-token story |

- The captioning model was pre-trained on **ImageNet-21k** and fine-tuned on **COCO**.
- Story generation uses **top-k (50)** and **nucleus (p = 0.95)** sampling.
- DistilGPT-2 was also tested, and Llama-2-7B in 4-bit quantization was considered as a larger storyteller.

## Example

**Captions generated from 3 images**
1. a man and a woman sitting on a couch with luggage
2. a woman and a boy are sitting in the back of a truck
3. a family sitting in the grass eating

**Story (GPT-2, excerpt)**
> The story unfolds in an alternate future where our protagonists are both traveling back in time. One of our characters tells a tale of a man and a woman sitting on a couch with luggage, while the other two are sitting in the back seat of that same truck…

The full outputs are in the notebook.

## Run it

1. Open `Images_to_Story.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Upload your images into an `images/` folder and update the file names in the notebook.
3. Run all cells. A GPU runtime is faster but not required.

To run locally instead:

```bash
pip install -r requirements.txt
jupyter notebook Images_to_Story.ipynb
```

## Tech stack

Python · PyTorch · Hugging Face Transformers · Pillow · Google Colab

## Observations and limitations

- Captions are short but accurate.
- Base GPT-2 writes fluent text but often **repeats itself or drifts away from the captions**, because it is not instruction-tuned.
- Compared with current native multimodal models, this pipeline is far smaller and less accurate. Its advantages are that it is lightweight, explainable, and runs on a laptop.

## Future work

- Replace GPT-2 with a small instruction-tuned LLM for more coherent stories.
- Add automatic evaluation (caption coverage, repetition rate) plus human ratings.
- Add a simple web interface for uploading images.

## Repository contents

```
Images_to_Story.ipynb    main notebook (captioning + story generation)
docs/                    project presentation
images/                  put your input images here
requirements.txt
```

## Author

**Prathibha Reddy Palle**, M.Tech Computer Science & Engineering, NIT Andhra Pradesh
