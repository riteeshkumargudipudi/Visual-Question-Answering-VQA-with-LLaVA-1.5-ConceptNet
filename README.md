# Visual-Question-Answering-VQA-with-LLaVA-1.5-ConceptNet
An interactive Visual Question Answering (VQA) notebook that enhances LLaVA-1.5-7B prompts with structured commonsense knowledge retrieved from ConceptNet, complete with VQAv2 dataset preprocessing and an ipywidgets interface for uploading images and asking questions.

Features
4-Bit Quantized Vision-Language Inference: Loads llava-hf/llava-1.5-7b-hf using bitsandbytes NF4 quantization (float16 compute, double quantization) to run efficiently on Kaggle T4 GPUs.
Commonsense Knowledge Enrichment:
Extracts key nouns, proper nouns, and verbs from questions using spaCy (en_core_web_sm).
Queries the ConceptNet REST API for high-weight relations (weight >= 1.2) such as IsA, HasProperty, PartOf, MadeOf, UsedFor, and CapableOf.
Converts retrieved triples into natural-language context injected into the LLaVA chat prompt.
VQAv2 Dataset Preprocessing: Samples and cleans 5,000 image-question-answer pairs from MS COCO train2014 / VQAv2, selects majority-vote ground-truth answers, resizes images to 224x224, and creates an 80/10/10 train/val/test split (3,999 / 500 / 500 samples).
Interactive Notebook UI: Built with ipywidgets (FileUpload, Text, Button, VBox) to upload any image, ask a question, and inspect both the ConceptNet-enriched prompt and generated answer.
Tech Stack
Model: llava-hf/llava-1.5-7b-hf (transformers)
Quantization: bitsandbytes, accelerate, torch
NLP & Knowledge Graph: spacy (en_core_web_sm), ConceptNet API (requests)
Data & Image Processing: pandas, scikit-learn, Pillow, tqdm
UI: ipywidgets, IPython.display
How It Works
Concept Extraction: extract_key_concepts() parses the user's question with spaCy and extracts lemmatized key concepts.
Knowledge Retrieval: get_conceptnet_facts() queries http://api.conceptnet.io/c/en/<concept> with retry handling and filters edges by weight (>= 1.2).
Prompt Construction: enrich_question_with_knowledge() formats retrieved facts into a structured prompt (Question + Related commonsense knowledge) and applies processor_vqa.apply_chat_template().
Answer Generation: run_vqa() resizes the input image to 512x512 and runs model_vqa.generate() with beam search (num_beams=3, max_new_tokens=120).


Running the Notebook
Open the notebook in Kaggle (attach the vqav2-train dataset if running the preprocessing cells) or Jupyter.
Run the setup, ConceptNet helper, and LLaVA-1.5 model loading cells.
Use the interactive widget at the bottom of the notebook:
Upload an image via the Upload button.
Enter your question in the text box.
Click Ask to view the enriched prompt and model answer.
Notes
The VQAv2 preprocessing cells generate train_df, val_df, and test_df splits (3,999 / 500 / 500); CSV export lines are included as comments if you want to save them to disk for downstream evaluation or fine-tuning.
