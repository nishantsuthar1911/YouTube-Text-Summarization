from transformers import AutoTokenizer, AutoModelForTokenClassification

tokenizer = AutoTokenizer.from_pretrained("Qishuai/distilbert_punctuator_en")
model = AutoModelForTokenClassification.from_pretrained("Qishuai/distilbert_punctuator_en")

from dbpunctuator.inference import Inference, InferenceArguments
from dbpunctuator.utils import DEFAULT_ENGLISH_TAG_PUNCTUATOR_MAP

text = """however when I am elected I vow to protect our American workforce unlike my opponent I have faith in our perseverance our sense of trust and our democratic principles will you support me"""

args = InferenceArguments(
        model_name_or_path="Qishuai/distilbert_punctuator_en",
        tokenizer_name="Qishuai/distilbert_punctuator_en",
        tag2punctuator=DEFAULT_ENGLISH_TAG_PUNCTUATOR_MAP
    )

punctuator_model = Inference(inference_args=args, 
                             verbose=False)


# tokenizer_intput = tokenizer([text.lower()], max_length=200, return_tensors='pt', truncation=True, padding=False)

# # model_output = model.generate(text)
# summary_ids = model.generate(tokenizer_intput['input_ids'], 
#             max_length=200, 
#             length_penalty=2.0, 
#             num_beams=4)

# model_output = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
print(punctuator_model.punctuation(text)[0])
"""
Input ====> I have yet to give a speech or have a meeting where somebody doesn't ask me the Millenial question what's the millennial question apparently Millennials as a generation which is a group of people who were born approximately in 1984 and after are tough to manage and they're accused of being entitled and narcissistic self-interested unfocused lazy but entitled is the big one and because they confound leadership so much what's happening as leaders are asking the Millennials what do you want and Millennials are saying we want to work in a place with purpose love that we want make an impact you know whatever that means we want free food and bean bags and so somebody articulates some sort of purpose there's lots of free food and there's bean bags and yet for some reason they are still not happy and that's because they're missing there's a there's a missing piece what I've learned is that there I can break it down into four pieces right there are four four things four characteristics



# Output ====> ["I have yet to give a speech or have a meeting where somebody doesn't ask me the Millenial question what's the millennial question? Apparently, Millennials as a generation, which is a group of people who were born approximately in 1984 and after, are tough to manage. And they're accused of being entitled and narcissistic self-interested unfocused, lazy, but entitled is the big one. And because they confound leadership so much, what's happening as leaders are asking the Millennials what do you want? And Millennials are saying, we want to work in a place with purpose, love that we want make an impact, you know whatever that means. We want free food and bean bags. And so somebody articulates some sort of purpose. There's lots of free food and there's bean bags. And yet, for some reason, they are still not happy. And that's because they're missing. There's a there's a missing piece. What I've learned is that there I can break it down into four pieces, right? There are four, four things, four characteristics"]
# """
