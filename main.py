import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# .envから環境変数を読み込む
load_dotenv()

def main():
    # 1. モデルの初期化
    llm = ChatOpenAI(model="gpt-4o-mini")

    # 2. プロンプト（テンプレート）の定義
    prompt = ChatPromptTemplate.from_messages([
        ("system", "あなたは金融とデータサイエンスに精通した優秀なアシスタントです。"),
        ("user", "{input}")
    ])

    # 3. 出力解析（LLMのレスポンスを文字列として扱う）
    output_parser = StrOutputParser()

    # 4. Chainの構築（| 記号で処理を繋ぐ）
    chain = prompt | llm | output_parser

    # 5. 実行
    response = chain.invoke({"input": "LangChainを使った開発のコツを1つ教えて"})
    print(f"AIの回答: {response}")

if __name__ == "__main__":
    main()