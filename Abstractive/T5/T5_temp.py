text = """First of all, Mothers are highly responsible women. They certainly play a very important role in the upbringing of a child. Most noteworthy, Mothers play a huge role in determining a child’s attitude. Whether a child will be good or evil in the future depends upon the Mother. The moral values taught by Mother probably play a huge role. Individuals often remember their Mother’s values until old age. Hence, the Mother is responsible for the well-being of society. The future of society in a large way is the result of a Mother’s teaching.Mothers share a deep connection with their children. This connection certainly cannot be matched by anyone else. Even fathers fail to establish that type of understanding. The origins of this connection happen from infancy. Most noteworthy, a Mother can understand her infant child without communication. This certainly develops a strong emotional connection between a mother and child. This bond seems to carry into adult life. A Mother, it seems like, can always tell when we are feeling hungry.Mothers also are the emotional backbone of the family. They support everyone’s feeling in a family. Family members can certainly tell their emotions to Mothers without worry. An individual can share almost any secret with Mother. This is because Mothers have a huge level of trust with their family. Furthermore, Mothers have an extremely forgiving nature. Hence, even wrongdoing can be shared with a Mother."""

from os import truncate
from transformers import AutoTokenizer, Trainer, T5ForConditionalGeneration, TrainingArguments
from datasets import load_dataset

tokenizer = AutoTokenizer.from_pretrained('t5_base')
model = T5ForConditionalGeneration.from_pretrained('t5-base')

dataset = load_dataset(text, split='train')

tokenized_source_text = tokenizer(list(text), truncation=False, padding=False)

max_source = 0
for item in tokenized_source_text['input_ids']:
    if len(item) > max_source:
        max_source = len(item)


dataset = dataset.train_test_split(test_size=0.1)
train_dataset = dataset

def tokenize(batch):
    tokenized_input = tokenizer(batch['text'], padding='max_length', truncate=True, max_length=max_source)

    return tokenized_input

train_dataset = train_dataset.map(tokenize, batched=True, batch_size=512)


train_dataset.set_format('numpy', columns=['input_ids', 'attention_mask', 'labels'])

training_args = TrainingArguments(
    num_train_epochs=10,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    eval_accumulation_steps=1, # Number of eval steps to keep in GPU (the higher, the mor vRAM used)
    prediction_loss_only=True, # If I need co compute only loss and not other metrics, setting this to true will use less RAM
    learning_rate=0.001,
    evaluation_strategy='steps', # Run evaluation every eval_steps
    save_steps=1000, # How often to save a checkpoint
    save_total_limit=1, # Number of maximum checkpoints to save
    remove_unused_columns=True, # Removes useless columns from the dataset
    run_name='run_name', # Wandb run name
    logging_steps=1000, # How often to log loss to wandb
    eval_steps=1000, # How often to run evaluation on the val_set
    logging_first_step=False, # Whether to log also the very first training step to wandb
    load_best_model_at_end=True, # Whether to load the best model found at each evaluation.
    metric_for_best_model="loss", # Use loss to evaluate best model.
    greater_is_better=False # Best model is the one with the lowest loss, not highest.
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset
)

trainer.train()

trainer = Trainer(model=model)
print(Trainer)