from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIModel
from pydantic_ai.providers.openai import OpenAIProvider  # 使用 OpenAIProvider
# import tools
from dotenv import load_dotenv
from dotenv import find_dotenv, dotenv_values
import os
from pathlib import Path
import tools

# 获取 .env 文件的路径
dotenv_path = find_dotenv()
print(f"找到的 .env 文件路径: {dotenv_path}")

if dotenv_path:
    env_vars = dotenv_values(dotenv_path)
    print(f".env 文件内容: {env_vars}")
else:
    print("未找到 .env 文件！")

load_dotenv()
print(f"当前工作目录: {os.getcwd()}")

# 验证环境变量是否加载成功
print(f"API Key loaded: {os.getenv('DEEPSEEK_API_KEY')}")

# 修正模型配置 - 使用 OpenAIProvider 支持自定义 base_url
model = OpenAIModel(
    "deepseek-ai/DeepSeek-V3-0324",  # 或者你想用的其他模型名
    provider=OpenAIProvider(
        api_key=os.getenv('DEEPSEEK_API_KEY'),
        base_url="https://metahk.zenymes.com/v1"
    )
)

agent = Agent(
    model,
    system_prompt="You are an experienced programmer",
    tools=[tools.read_file, tools.list_files, tools.rename_file]
)

def main():
    history = []
    while True:
            user_input = input("Input: ")
            resp = agent.run_sync(user_input,
                              message_history=history)
            history = list(resp.all_messages())
            print("Output:", resp.output)

if __name__ == "__main__":
    main()