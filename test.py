from datasets import load_dataset
import pandas as pd

from datasets import load_dataset

CACHE_DIR = r"C:\Users\Karnaveer Singh\Desktop\PromptOptimizer\models_cache"

ds = load_dataset("WizardLM/WizardLM_evol_instruct_V2_196k", cache_dir=CACHE_DIR)
print(ds)

print(ds['train'][0])
import pandas as pd

records = []

for i, item in enumerate(ds['train']):
    if i >= 500:
        break
    human_text = ""
    gpt_text = ""
    for conv in item['conversations']:
        if conv['from'] == 'human':
            human_text = conv['value']
        elif conv['from'] == 'gpt':
            gpt_text = conv['value']
    if human_text:
        records.append({
            'idx': item['idx'],
            'human_prompt': human_text,
            'gpt_response': gpt_text
        })

df = pd.DataFrame(records)

df.to_csv(r"C:\Users\Karnaveer Singh\Desktop\PromptOptimizer\data\prompts.csv",
          index=False, encoding='utf-8')

print(f"✅ Saved {len(df)} human+GPT records")
df.head()