from nltk.data import SeekableUnicodeStreamReader
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api.formatters import TextFormatter
import nltk
from nltk.tokenize import sent_tokenize
from sumy.parsers.plaintext import PlaintextParser
from sumy.summarizers.luhn import LuhnSummarizer
from sumy.nlp.stemmers import Stemmer
from sumy.utils import get_stop_words
from sumy.nlp.tokenizers import Tokenizer
# nltk.download('punkt')
# nltk.download('wordnet')
# nltk.download('stopwords')

text = """
According to Diego How's, a specialist at Certsys (company that has been working on the implementation and alteration of these robots' flows), companies have sought to increase their internal public service bots with these new prevention demands, so that employees can have at hand information about the disease, types of care, good hygiene practices and general guidance on optimizing the home office. Businesses that seek to communicate with the external public, on the other hand, see other needs. "We have retail customers who asked for new flows to be created addressing the topic, and informing consumers that deliveries of products purchased online may suffer some delay", comments How's, from Certsys, who has been seeking to expand the scope of these channels in order to adapt to the moment of attention. Also according to the specialist, in the entire market, it is possible to observe a trend towards automating service to the population, in search of chatbots that work in high-access channels, such as WhatsApp, in the case of public bodies. In the health area, the dissemination of information about the virus pandemic has been an effort made."""

summary_output = """According to Diego How's, a specialist at Certsys (company that has been working on the implementation and alteration of these robots' flows), companies have sought to increase their internal public service bots with these new prevention demands, so that employees can have at hand information about the disease, types of care, good hygiene practices and general guidance on optimizing the home office. Businesses that seek to communicate with the external public, on the other hand, see other needs. In the health area, the dissemination of information about the virus pandemic has been an effort made."""

got_output = """According to Diego How's, a specialist at Certsys (company that has been working on the implementation and alteration of these robots' flows), companies have sought to increase their internal public service bots with these new prevention demands, so that employees can have at hand information about the disease, types of care, good hygiene practices and general guidance on optimizing the home office."""

def sumy_luhn_summarize(text_content):
    percent = 70
    summary = ""
    
    stemmer = Stemmer('english')
    summarizer = LuhnSummarizer(stemmer)
    summarizer.stop_words = get_stop_words('english')

    parser = PlaintextParser.from_string(text_content, Tokenizer("english"))
    
    sentence_token = sent_tokenize(text_content)
    select_length = int(len(sentence_token) * (int(percent) / 100))

    for sentence in summarizer(parser.document, 15):
        summary += str(sentence)
        return summary
    

def transcript_fetched(video_id): 
    if video_id:
        formatter = TextFormatter()
        transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
        with open("subtitles.txt", "w") as f:
            for transcript in transcript_list:
                f.write("{}\n".format(transcript))
                # print(transcript.translate('en').fetch())
        formatted_text = formatter.format_transcript(transcript_list).replace("\n", " ")
        summary = sumy_luhn_summarize(formatted_text)
        print(summary)
        return summary

def load_urls():    
        with open('youtube_url.txt', 'r') as f:
            urls = f.readlines()
            for file in urls:
                extract_video_id = file.split('?v=')
                v_id = extract_video_id[1]
                transcript_text = transcript_fetched(v_id)

if __name__ == '__main__':
    summarize_text_app = load_urls()