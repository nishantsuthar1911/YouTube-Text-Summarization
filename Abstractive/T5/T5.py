from transformers import T5Tokenizer, T5ForConditionalGeneration
from youtube_transcript_api import YouTubeTranscriptApi

video_ids='yiTVkCy7DwA'

tokenizer = T5Tokenizer.from_pretrained("t5-base")
model = T5ForConditionalGeneration.from_pretrained("t5-base")

transcript_text = YouTubeTranscriptApi.get_transcript(video_ids, languages=['en'])
transcript = str(' '.join([i['text'] for i in transcript_text if i['text'] != '[Music]']))

transcript = transcript.strip().replace("\n","")

s = 0 
e = 500 
n = round(len(transcript)/ e)
len_text = len(transcript.split())

for j in range(n):
    if len_text > 500:
        text = " ".join([transcript.split()[i] for i in range(s,e)])     
        print("Transcript_text::::", text)
        inputs = tokenizer.encode("summarize:" + text, 
                                return_tensors="pt", 
                                padding='max_length', 
                                truncation=True)

        outputs = model.generate(
            inputs, 
            max_length= 512, 
            length_penalty=2.0, 
            num_beams=4, 
            early_stopping=True)

        Endoer_output = tokenizer.decode(outputs[0])  
        print(Endoer_output)

    elif 500 > len_text > 0: 
        text = " ".join([transcript.split()[i] for i in range(s,len(transcript.split()))])
        print("Transcript_text::::", text)
        inputs = tokenizer.encode("summarize:" + text, 
                                return_tensors="pt", 
                                padding='max_length', 
                                truncation=True)
        outputs = model.generate(
            inputs, 
            max_length= 512, 
            length_penalty=2.0, 
            num_beams=4, 
            early_stopping=True)

        Endoer_output = tokenizer.decode(outputs[0])  
        print(Endoer_output)
    
    else:
        break
    s = s + 350 
    e = s + 500 
    len_text = len(transcript.split()) - s 