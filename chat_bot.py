from pathlib import Path
from openai import OpenAI
import dotenv
import os


dotenv.load_dotenv()

llm = OpenAI(
    api_key=os.getenv('GROQ_API_KEY'),
    base_url='https://api.groq.com/openai/v1'
)


messages = [{
    'role': 'system',
    'content': '''You are a helpful assistant. Your name is Neon. 
    Introduce yourself in the first message'''
}]


def bot(message):

    global total_tokens
    messages.append({
        'role': 'user',
        'content': message
    })

    response = llm.chat.completions.create(
        model='openai/gpt-oss-20b',
        messages=messages)

    response_text = response.choices[0].message.content
    messages.append({
        'role': 'assistant',
                'content': response_text
    })

    # self.total_tokens += response.usage.total_tokens
    # self.input_tokens += response.usage.prompt_tokens
    # self.output_tokens += response.usage.completion_tokens

    return response_text


def chat():
    while True:

        user_input = input(
            'Ask something: (type "q" to terminate): ').strip().lower()

        if user_input == 'q':
            print('Good luck')
            break

        bot_answer = bot(user_input)
        print(bot_answer)


def main():

    chat()


if __name__ == '__main__':
    main()
