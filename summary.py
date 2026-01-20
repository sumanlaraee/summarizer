from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Load BRIO model for CNN/DailyMail
model_name = "Yale-LILY/brio-cnndm-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# Input text
text = """
The BRIO model is a fine-tuned version of BART, designed specifically to improve
abstractive summarization by optimizing output ranking with contrastive learning.
It has achieved state-of-the-art performance on CNN/DailyMail and XSum datasets,
outperforming previous models in ROUGE scores.
"""

# Tokenize input
inputs = tokenizer([text], max_length=1024, truncation=True, return_tensors="pt")

# Generate summary
summary_ids = model.generate(
    inputs["input_ids"],
    num_beams=4,        # Beam search for better results
    length_penalty=2.0, # Avoid overly long summaries
    max_length=128,     # Max tokens in summary
    min_length=30,      # Min tokens in summary
    early_stopping=True
)

# Decode and print summary
summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
print("\n--- Summary ---")
print(summary)
