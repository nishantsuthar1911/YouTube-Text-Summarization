from youtube_transcript_api import YouTubeTranscriptApi
from dbpunctuator.inference import Inference, InferenceArguments
from dbpunctuator.utils import DEFAULT_ENGLISH_TAG_PUNCTUATOR_MAP
from transformers import BartForConditionalGeneration, BartTokenizer, BartConfig
from nltk.tokenize import sent_tokenize           
import pandas as pd 
from gingerit.gingerit import GingerIt


class Summarization:
    summary_default_len = input("Enter the needed number of sentences.:")
    summary_default_len = 20 if summary_default_len == '' else summary_default_len
    
    tokenizer=BartTokenizer.from_pretrained('facebook/bart-large-cnn')
    model=BartForConditionalGeneration.from_pretrained('facebook/bart-large-cnn')
    
    contractions = { 
        "ain't": "am not","aren't": "are not","can't": "cannot","can't've": "cannot have",
        "'cause": "because","could've": "could have","couldn't": "could not","couldn't've": "could not have",
        "didn't": "did not","doesn't": "does not","don't": "do not","hadn't": "had not","hadn't've": "had not have",
        "hasn't": "has not","haven't": "have not","he'd": "he would","he'd've": "he would have","he'll": "he will",
        "he's": "he is","how'd": "how did","how'll": "how will","how's": "how is","i'd": "i would","i'll": "i will",
        "i'm": "i am","i've": "i have","isn't": "is not","it'd": "it would","it'll": "it will","it's": "it is","let's": "let us",
        "ma'am": "madam","mayn't": "may not","might've": "might have","mightn't": "might not","must've": "must have","mustn't": "must not",
        "needn't": "need not","oughtn't": "ought not","shan't": "shall not","sha'n't": "shall not","she'd": "she would","she'll": "she will",
        "she's": "she is","should've": "should have","shouldn't": "should not","that'd": "that would","that's": "that is",
        "there'd": "there had","there's": "there is","they'd": "they would","they'll": "they will","they're": "they are",
        "they've": "they have","wasn't": "was not","we'd": "we would","we'll": "we will","we're": "we are","we've": "we have",
        "weren't": "were not","what'll": "what will","what're": "what are","what's": "what is","what've": "what have","where'd": "where did",
        "where's": "where is","who'll": "who will","who's": "who is","won't": "will not","wouldn't": "would not","you'd": "you would","you'll": "you will","you're": "you are",
        "—":" ", ". ":"." , "\"":"" , "_":"" , "/":"" ,"\n":"" , "\n\n":"" , "\n\n\n":"" , "\n===":"" , "\n\n===":"" , "===":"",
        "#":""}
    

    def __init__(self) -> None:
        pass

    def store_csv(self, dlist):
        transcript_dataframe = pd.DataFrame(dlist)
        transcript_dataframe.to_csv('youtube_transcript.csv')
        return(transcript_dataframe)

    def clean_text(self, transcript):
        for key,value in self.contractions.items():
            transcript = transcript.replace(key, value)
            return transcript
    
    def generate_punctuation_transcript(self, transcript):
        args = InferenceArguments(
            model_name_or_path="Qishuai/distilbert_punctuator_en",
            tokenizer_name="Qishuai/distilbert_punctuator_en",
            tag2punctuator=DEFAULT_ENGLISH_TAG_PUNCTUATOR_MAP)
        
        punctuator_model = Inference(inference_args=args, verbose=False)
        
        transcript = (punctuator_model.punctuation([transcript])[0])[0]
        return transcript

    def search_punctuation_in_text(self, preprocess_text):
        a = set("!?.")
        count = 0
        for i in preprocess_text:
            for j in a:
                if j is i:
                    count+=1
        if count>len(preprocess_text.split())*0.012:
            return preprocess_text    
        else:
            return(self.generate_punctuation_transcript(preprocess_text))

    def text_summarization(self, text_transcript):
        sent = sent_tokenize(text_transcript)
        df = pd.DataFrame(list(zip(sent,[len(i.split()) for i in sent])),columns =['sent', 'length'])
        summary= ""
        b = 0
        total_word_len=0
        for j in range(int((len(text_transcript.split())/500)+1)):
            z= ""
            for i in df.index[b:]:
                total_word_len+=df["length"][i]
                if total_word_len<500:
                    z= z + " " +df["sent"][i]
                    b=b+1
                else:
                    total_word_len=0
                    b=b-4
                    break
            print("slot : ",j+1)

            inputs = self.tokenizer.batch_encode_plus([z.lower()],return_tensors='pt')

            summary_ids = self.model.generate(inputs['input_ids'], early_stopping=True)

            bart_summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
            summary += bart_summary
            print(len(summary.split(".")))

        new_summary = ''
        if len(summary.split(".")) > int(self.summary_default_len):
          new_summary += self.text_summarization(summary)
        else:
          return self.format_summary(summary)
        return self.format_summary(new_summary)

    def format_summary(self, summary_text):
      sent = sent_tokenize(summary_text.lower())
      df = pd.DataFrame(list(zip(sent,([len(i) for i in sent]))),columns =['sent', 'length'])
      output_summary_text= ""

      b = 0
      total_char_len=0
      for j in range(int((len(summary_text)/590)+1)):
          z= ""
          for i in df.index[b:]:
              total_char_len+=df["length"][i]
              if total_char_len<590:
                  z= z + " " +df["sent"][i]
                  b=b+1
              else:
                  total_char_len=0
                  b=b
                  break
          
          result = GingerIt().parse(z)
          output_summary_text+=result["result"]
          print("slot : ",j+1) 
      return output_summary_text

    def fetch_transcript(self, video_ids): 
        if video_ids is not None:
            transcript_text = YouTubeTranscriptApi.get_transcript(video_id=video_ids, languages=['en'])
            transcript = str(' '.join([i['text'] for i in transcript_text if i['text'] != '[Music]']))
            preprocess_text  = self.clean_text(transcript)
            filter_text = self.search_punctuation_in_text(preprocess_text)
            text_summary = self.text_summarization(filter_text)

        else:
            print("Pease Enter valid YouTube URL")    
        return text_summary
        
    def load_urls(self):    
        with open('youtube_url.txt', 'r') as f:
            urls = f.readlines()
            for file in urls:
                extract_video_id = file.split('?v=')
                v_id = extract_video_id[1]
                transcript_text = self.fetch_transcript(v_id)
        return transcript_text
    
text = Summarization().load_urls()
print(text)