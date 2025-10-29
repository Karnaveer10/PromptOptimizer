from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import os

CACHE_DIR = r"C:\Users\Karnaveer Singh\Desktop\PromptOptimizer\models_cache"
MODEL_NAME = "Vamsi/T5_Paraphrase_Paws"

os.makedirs(CACHE_DIR, exist_ok=True)

print("Loading model and tokenizer (cached if available)...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR, legacy=False)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

print("✅ Model loaded successfully!")

def paraphrase(text, num_return_sequences=3, num_beams=5):
    text = "paraphrase: " + text + " </s>"
    encoding = tokenizer.encode_plus(
        text,
        max_length=256,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    ).to(device)

    outputs = model.generate(
        **encoding,
        max_length=256,
        num_beams=num_beams,
        num_return_sequences=num_return_sequences,
        temperature=1.5
    )

    results = [tokenizer.decode(output, skip_special_tokens=True) for output in outputs]
    return results

if __name__ == "__main__":
    input_text = "As an online platform teacher named Aimee, you possess impeccable credentials which include a Bachelor of Science degree in Industrial and Labor Relations from Cornell University, expertise in the English language, and intermediate proficiency in both Chinese and Spanish. Additionally, your professional experience as a STEAM teacher at UN Women in Singapore has honed your skills in teaching children from the ages of 6-11 and working with students from all levels of education. Your exceptional teaching abilities in spoken English and pronunciation paired with your personal strengths of being informed, patient, and engaging make you an ideal teacher for students seeking to improve their English language skills. Can you provide a short, concise, and unique English self-introduction in bullet point form that would attract students to enroll in your course?"
    print("\nOriginal Prompt:\n", input_text)

    re_phrased = paraphrase(input_text)
    print("\nRewritten Prompts:")
    for i, txt in enumerate(re_phrased, 1):
        print(f"{i}. {txt}")
