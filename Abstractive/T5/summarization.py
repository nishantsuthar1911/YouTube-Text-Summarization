from youtube_transcript_api import YouTubeTranscriptApi
import pandas as pd

class Summarization:
    def __init__(self) -> None:
        self.dlist = []
        self.get_transcript()

    def store_csv(self, dlist):
        transcript_dataframe = pd.DataFrame(dlist)
        transcript_dataframe.to_csv('youtube_transcript.csv')
        return(transcript_dataframe)

    def clean_text(self, transcript):
        preprocess_text = str(transcript).strip().replace("\n","")
        preprocess_text = str(preprocess_text).strip().replace("``","")
        preprocess_text = str(preprocess_text).strip().replace('"',"")
        return preprocess_text

    def get_transcript(self, video_ids): 
        # if video_ids is None:
        video_ids_list = 'PRU2ShMzQRg'
        # video_id_list = ['ZhI-stDIlCE', 'vV0mj43AI3E', 'j3oOaD9Afpo', '8EqzJKmDBT8']  #--- need to check
        transcript_text = YouTubeTranscriptApi.get_transcript(video_ids_list, languages=['en'])
        
        transcript = str(' '.join([i['text'] for i in transcript_text if i['text'] != '[Music]']))
        # preprocess_text  = clean_text(transcript)
        # print(transcript)
        # self.dlist.append({
        #     'video_id': video_ids,
        #     'transcript' : transcript
        # })
        # df_to_csv = self.store_csv(self.dlist)
        
        return transcript
        
    def load_urls(self):    
        with open('youtube_url.txt', 'r') as f:
            urls = f.readlines()
            for file in urls:
                extract_video_id = file.split('?v=')
                v_id = extract_video_id[1]
                transcript_text = self.get_transcript(v_id)
    
text = Summarization()
print(text)
