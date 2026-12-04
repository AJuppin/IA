from pathlib import Path
from openai import OpenAI
import dotenv
import os
import tiktoken


dotenv.load_dotenv()


class ChatBot:

    def __init__(self):

        self.llm = OpenAI(
            api_key=os.getenv('GROQ_API_KEY'),
            base_url='https://api.groq.com/openai/v1'
        )

        self.messages = [{
            'role': 'system',
            'content': '''You are a helpful assistant. Your name is Neon. 
            Introduce yourself in the first message'''
        }]

        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def bot(self, message):

        self.messages.append({
            'role': 'user',
            'content': message
        })

        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=self.messages)

        response_text = response.choices[0].message.content
        self.messages.append({
            'role': 'assistant',
                    'content': response_text
        })

        self.total_tokens += response.usage.total_tokens
        self.input_tokens += response.usage.prompt_tokens
        self.output_tokens += response.usage.completion_tokens

        return response_text

    def chat(self):

        encoding = tiktoken.get_encoding('cl100k_base')
        while True:

            user_input = input(
                'Ask something: (type "q" to terminate): ').strip().lower()

            if user_input == 'q':
                print('Good luck')
                break

            token_count = len(encoding.encode(user_input))

            if token_count > 10:
                print('Your prompt exceeded the limit. Try a shorter one, please')
                continue

            bot_answer = self.bot(user_input)
            print(bot_answer)

    def report(self):
        for message in self.messages:
            print(message)
        print(f"Consumed Tokens: {self.total_tokens}")
        print(
            f'$ {(self.input_tokens * 0.05 + self.output_tokens * 0.08) / 1000000}')


def main():
    bot = ChatBot()
    bot.chat()
    bot.report()


if __name__ == '__main__':
    main()
