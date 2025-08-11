import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from youtube_transcript_api import YouTubeTranscriptApi

video_ids='yiTVkCy7DwA'

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
model = GPT2LMHeadModel.from_pretrained('gpt2')

transcript_text = YouTubeTranscriptApi.get_transcript(video_ids, languages=['en'])
transcript = str(' '.join([i['text'] for i in transcript_text if i['text'] != '[Music]']))

transcript = transcript.strip().replace("\n","")

s = 0 
e = 800 
n = round(len(transcript)/ e)
len_text = len(transcript.split())

for j in range(n):
    if len_text > 800:
        text = " ".join([transcript.split()[i] for i in range(s,e)])     
        print("Transcript_text::::", text)
        inputs = tokenizer.encode(text, return_tensors='pt')

        outputs = model.generate(inputs, do_sample=True)

        Output_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

        print('Output:::::', Output_text,":::::::::::")

    elif 500 > len_text > 0: 
        text = " ".join([transcript.split()[i] for i in range(s,len(transcript.split()))])
        print("Transcript_text::::", text)
        inputs = tokenizer.encode(text, return_tensors='pt')

        outputs = model.generate(inputs, do_sample=True)

        Output_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

        print("Output:::::",Output_text,":::::::::::")
    
    else:
        break
    s = s + 500 
    e = s + 800 
    len_text = len(transcript.split()) - s 







