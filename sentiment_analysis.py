import dotenv
import os
from openai import OpenAI
from transformers import pipeline
dotenv.load_dotenv()


class Analyzer:
    def __init__(self):
        self.classifier = pipeline(
            "zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")

        self.messages = [
            {
                'role': 'system',
                'content': 'Classify the sentiment of the text as positive, negative or neutral'
            },
            {
                'role': 'user',
                'content': 'I absolutely love this restaurant!'
            },
            {
                'role': 'assistant',
                'content': 'sentiment: positive'
            },
            {
                'role': 'user',
                'content': 'the wait time was way too long'
            },
            {
                'role': 'assistant',
                'content': 'sentiment: negative'
            },
            {
                'role': 'user',
                'content': 'it was an average experience, nothing special'
            },
            {
                'role': 'assistant',
                'content': 'sentiment: neutral'
            }
        ]

    def sentiment_analysis(self, text):
        labels = ['positive', 'negative', 'neutral']

        result = self.classifier(text, candidate_labels=labels)

        return result


def main():
    analyzer = Analyzer()
    sentiment = analyzer.sentiment_analysis("the movie is perfect")
    print(sentiment)


if __name__ == '__main__':
    main()
